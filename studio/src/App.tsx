import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';

import presetsRaw from './data/presets.json';
import { TRUST_BOUNDARY } from './data/trustBoundary';
import { disassembleArm64, parseWordsHex } from './engine/arm64Decoder';
import { auditArm64Static, type AuditedLine, type StaticAuditSummary } from './engine/ctAudit';
import { scanStraightLineRegions, type ScannedRegion } from './engine/loopAndRegion';
import { parseMachOObject, type MachOSymbol, type ParsedMachO } from './engine/macho';
import { autoPatchMachOWithZ3, type MachOAutoPatchResult } from './engine/machoPatcher';
import {
  ANE_OZAKI_PRESETS,
  proveAneOzakiWasm,
  runStandardAneSignatureProbes,
  synthesizeStickyCancellationWasm,
  type AneOzakiConfig,
  type AneOzakiProofResult,
  type StickyWitnessResult,
} from './engine/aneNumerics';
import {
  SCI_AUDIT_PRESETS,
  runSciAuditPresetWasm,
  type SciAuditWasmResult,
  type SciPresetId,
} from './engine/sciAudit';
import {
  connectLocalBridge,
  loadStoredBridgeToken,
  runBridgeDudect,
  runBridgeOptMachO,
  runBridgeSciAudit,
  saveStoredBridgeToken,
  type BridgeDudectReceipt,
  type BridgeHandshakeInfo,
  type BridgeOptObjResult,
  type BridgeSciAuditResult,
} from './engine/localBridge';
import {
  applySurgicalPatch,
  computeMinimalPatch,
  formatSurgicalPatch,
  formatWordsHex,
  parseSurgicalPatch,
} from './engine/surgicalPatch';
import { initZ3Wasm, proveArm64Equivalence, type ProofAbi, type ProofResult } from './engine/z3Prover';

interface Preset {
  id: string;
  category: string;
  title: string;
  subtitle: string;
  abi: ProofAbi;
  inRw: boolean;
  secretX2: boolean;
  x2IsBuf?: boolean;
  domainLabel: string;
  m1Summary: string;
  baselineLabel: string;
  candidateLabel: string;
  baselineWords: string;
  candidateWords: string;
  baselineDisasm?: string[];
  candidateDisasm?: string[];
  notes?: string;
}

const PRESETS = presetsRaw as Preset[];

const SAMPLE_OBJECTS = [
  { id: 'monocypher', label: 'monocypher_O2.o', url: './samples/monocypher_O2.o' },
  { id: 'monocypher_elf', label: 'monocypher_linux_arm64_O2.o', url: './samples/monocypher_linux_arm64_O2.o' },
  { id: 'elf64_csel_ldr', label: 'elf64_csel_ldr_O2.o', url: './samples/elf64_csel_ldr_O2.o' },
  { id: 'secp256k1', label: 'secp256k1_O2.o', url: './samples/secp256k1_O2.o' },
  { id: 'tweetnacl', label: 'tweetnacl_O2.o', url: './samples/tweetnacl_O2.o' },
  { id: 'tinyaes', label: 'tinyaes_O2.o', url: './samples/tinyaes_O2.o' },
];

function triggerDownload(data: Uint8Array | string, filename: string, mime: string) {
  const blob =
    typeof data === 'string'
      ? new Blob([data], { type: mime })
      : new Blob([data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength) as ArrayBuffer], {
          type: mime,
        });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

const PRESET_OPTIONS: Record<string, string> = {
  tweetnacl_vs_monocypher_16: 'TweetNaCl == Monocypher (verify16) — 2^256 equiv',
  tweetnacl_verify32_superopt: 'TweetNaCl verify32 superopt — -54.5% / 1.39x M1',
  monocypher_fe_cswap: 'Monocypher _fe_cswap — 384B -> 92B, 0 stack',
  clang_o2_vs_o3_cswap_leak: 'Apple Clang 16 -O2 -> -O3 cswap — [! CT LEAK]',
  tinyaes_sbox_vs_feataes: 'tiny-AES-c S-Box vs FEAT_AES — 16 S-BOX / 16.5x',
  macos_ams_scalar_superopt: 'AppleMediaServices 2-bit switch — 2^384 / -25%',
  neon_feat_sha3_xar: 'FEAT_SHA3 xar.2d fusion — 2^512 / -60%',
  libsodium_verify32_neon: 'libsodium verify_32 -> NEON — 128B -> 40B, 70x M1',
  secp256k1_scalar_cmov: 'Bitcoin secp256k1 scalar_cmov — 116B -> 40B, 1.73x',
  mbedtls_ct_uint_lt: 'MbedTLS 3.6 ct_uint_lt FEAT_DIT — 36B -> 12B, 2.1x',
  loop_unroll_rk_table: 'Loop Induction: K=8 vs 2x K=4 + RO x2 Table — O(1) gcd=4',
  loop_24r_feat_sha3_eor3: 'Loop Induction: 24-Round ARX + eor3.16b — O(1) -33% body',
  region_keccak_rax1_bcax: 'Region: Keccak theta+chi rax1.2d + bcax.16b — -60% FEAT_SHA3',
};

function safeParseAndAudit(hexStr: string): {
  words: number[];
  audit: StaticAuditSummary | null;
  error: string | null;
} {
  try {
    const words = parseWordsHex(hexStr);
    if (words.length === 0) return { words: [], audit: null, error: 'empty word stream' };
    const decoded = disassembleArm64(words);
    return { words, audit: auditArm64Static(decoded), error: null };
  } catch (e) {
    return { words: [], audit: null, error: e instanceof Error ? e.message : String(e) };
  }
}

function mutateOneInstruction(words: number[]): string {
  if (words.length < 2) return words.map((w) => w.toString(16).padStart(8, '0')).join(' ');
  const copy = words.slice();
  // Prefer mutating an eor3.16b / bcax.16b (flip bit 21: eor3 <-> bcax) if present
  const sha3Idx = copy.findIndex(
    (x) => ((x & 0xffe00000) >>> 0) === 0xce000000 || ((x & 0xffe00000) >>> 0) === 0xce200000,
  );
  if (sha3Idx >= 0) {
    copy[sha3Idx] = (copy[sha3Idx] ^ 0x00200000) >>> 0;
    return copy.map((x) => x.toString(16).padStart(8, '0')).join(' ');
  }
  let idx = copy.length - 2;
  const w = copy[idx] >>> 0;
  if (((w & 0xffe00c00) >>> 0) === 0x5a800000 || ((w & 0xffe00c00) >>> 0) === 0x9a800000) {
    copy[idx] = (w ^ 0x00001000) >>> 0;
  } else if (((w & 0xffe00000) >>> 0) === 0xce800000) {
    copy[idx] = (w ^ 0x00000400) >>> 0;
  } else if ((w & 0x3b000000) === 0x39000000 || (w & 0x3a000000) === 0x28000000) {
    const eorIdx = copy.findIndex(
      (x) => ((x & 0x9f20fc00) >>> 0) === 0x2e201c00 || ((x & 0x9f20fc00) >>> 0) === 0x0e201c00,
    );
    idx = eorIdx >= 0 ? eorIdx : Math.max(0, copy.length - 3);
    copy[idx] = (copy[idx] ^ 0x00400000) >>> 0;
  } else {
    copy[idx] = (w ^ 0x00000400) >>> 0;
  }
  return copy.map((x) => x.toString(16).padStart(8, '0')).join(' ');
}

function formatLineFlags(line: AuditedLine, isFormalSecretBranch: boolean): string {
  const tags: string[] = [];
  if (isFormalSecretBranch) {
    const isLoad = line.mnemonic.toLowerCase().startsWith('ldr');
    tags.push(isLoad ? '[! secret-addr]' : '[! secret-br]');
  }
  for (const b of line.badges) {
    if (b === 'SECRET-BRANCH' && !isFormalSecretBranch) tags.push('[! br]');
    else if (b === 'SECRET-TABLE') tags.push('[! s-box]');
    else if (b === 'SECRET-ADDR' && !isFormalSecretBranch) tags.push('[! csel-ldr]');
    else if (b === 'VAR-TIME-DIV') tags.push('[! div]');
    else if (b === 'STACK-SPILL') tags.push('stack');
    else if (b === 'WIDEN-BLOAT') tags.push('widen');
    else if (b === 'HW-CRYPTO') tags.push('[+ hw]');
  }
  return tags.join(' ');
}

export default function App() {
  const [activeTab, setActiveTab] = useState<'prover' | 'macho' | 'ane' | 'sci'>('prover');
  const [selectedPresetId, setSelectedPresetId] = useState<string>(PRESETS[1].id);
  const [showAdvanced, setShowAdvanced] = useState<boolean>(false);
  const [showPatchDrawer, setShowPatchDrawer] = useState<boolean>(false);
  const [showTrustDrawer, setShowTrustDrawer] = useState<boolean>(false);
  const [patchText, setPatchText] = useState<string>('');
  const [patchError, setPatchError] = useState<string | null>(null);

  const activeIndex = useMemo(
    () => Math.max(0, PRESETS.findIndex((p) => p.id === selectedPresetId)),
    [selectedPresetId],
  );
  const activePreset = PRESETS[activeIndex] ?? PRESETS[0];

  const [baselineLabel, setBaselineLabel] = useState(activePreset.baselineLabel);
  const [candidateLabel, setCandidateLabel] = useState(activePreset.candidateLabel);
  const [baselineHex, setBaselineHex] = useState(activePreset.baselineWords);
  const [candidateHex, setCandidateHex] = useState(activePreset.candidateWords);
  const [abi, setAbi] = useState<ProofAbi>(activePreset.abi);
  const [inRw, setInRw] = useState<boolean>(activePreset.inRw);
  const [secretX2, setSecretX2] = useState<boolean>(activePreset.secretX2);
  const [x2IsBuf, setX2IsBuf] = useState<boolean>(Boolean(activePreset.x2IsBuf));
  const [isMutated, setIsMutated] = useState(false);

  const [z3Status, setZ3Status] = useState<'loading' | 'ready' | 'solving' | 'error'>('loading');
  const [proof, setProof] = useState<ProofResult | null>(null);
  const runIdRef = useRef(0);

  const [parsedObj, setParsedObj] = useState<ParsedMachO | null>(null);
  const [machoError, setMachoError] = useState<string | null>(null);
  const [selectedSymName, setSelectedSymName] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [loadingSample, setLoadingSample] = useState<string | null>(null);
  const [patchResult, setPatchResult] = useState<MachOAutoPatchResult | null>(null);
  const [patchingStatus, setPatchingStatus] = useState<string | null>(null);

  // [3] ANE Numerics & Ozaki Z3-Wasm Lab state
  const [aneCfg, setAneCfg] = useState<AneOzakiConfig>(ANE_OZAKI_PRESETS[0].config);
  const [aneResult, setAneResult] = useState<AneOzakiProofResult | null>(null);
  const [aneBusy, setAneBusy] = useState<boolean>(false);
  const [stickyResult, setStickyResult] = useState<StickyWitnessResult | null>(null);
  const [stickyBusy, setStickyBusy] = useState<boolean>(false);
  const aneProbes = useMemo(() => runStandardAneSignatureProbes(), []);

  // [4] IEEE-754 Sci-Audit Z3-Wasm + Local Bridge state
  const [sciPresetId, setSciPresetId] = useState<SciPresetId>(SCI_AUDIT_PRESETS[0].id);
  const [sciWasmResult, setSciWasmResult] = useState<SciAuditWasmResult | null>(null);
  const [sciWasmBusy, setSciWasmBusy] = useState<boolean>(false);
  const [sciBridgeMode, setSciBridgeMode] = useState<'check-spec' | 'diff-c'>(SCI_AUDIT_PRESETS[0].bridgeParams.mode);
  const [sciBridgeCode, setSciBridgeCode] = useState<string>(SCI_AUDIT_PRESETS[0].bridgeParams.c_code);
  const [sciBridgeSpec, setSciBridgeSpec] = useState<string>(SCI_AUDIT_PRESETS[0].bridgeParams.spec ?? 'nan_propagates');
  const [sciBridgeRefFlags, setSciBridgeRefFlags] = useState<string>('-O2 -fno-fast-math');
  const [sciBridgeTgtFlags, setSciBridgeTgtFlags] = useState<string>('-O3 -ffast-math');
  const [sciBridgeNArgs, setSciBridgeNArgs] = useState<number>(SCI_AUDIT_PRESETS[0].bridgeParams.n_fp_args);
  const [sciBridgeRetType, setSciBridgeRetType] = useState<string>(SCI_AUDIT_PRESETS[0].bridgeParams.ret_type);
  const [sciBridgeResult, setSciBridgeResult] = useState<BridgeSciAuditResult | null>(null);
  const [sciBridgeError, setSciBridgeError] = useState<string | null>(null);
  const [sciBridgeBusy, setSciBridgeBusy] = useState<boolean>(false);
  const activeSciPreset = useMemo(
    () => SCI_AUDIT_PRESETS.find((p) => p.id === sciPresetId) ?? SCI_AUDIT_PRESETS[0],
    [sciPresetId],
  );

  // Optional Phase 2 Local Apple Silicon `./anc bridge` (Brain-vs-Hands)
  const [bridge, setBridge] = useState<BridgeHandshakeInfo | null>(null);
  const [bridgeStatus, setBridgeStatus] = useState<'idle' | 'connecting' | 'connected' | 'offline'>('idle');
  const [bridgeBusy, setBridgeBusy] = useState<string | null>(null);
  const [bridgeDudect, setBridgeDudect] = useState<BridgeDudectReceipt | null>(null);
  const [bridgeOptRes, setBridgeOptRes] = useState<BridgeOptObjResult | null>(null);
  const [bridgeError, setBridgeError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const baselineParsed = useMemo(() => safeParseAndAudit(baselineHex), [baselineHex]);
  const candidateParsed = useMemo(() => safeParseAndAudit(candidateHex), [candidateHex]);

  const runProof = useCallback(
    async (opts: { bHex: string; cHex: string; abi: ProofAbi; inRw: boolean; secretX2: boolean; x2IsBuf?: boolean }) => {
      const myId = ++runIdRef.current;
      const bp = safeParseAndAudit(opts.bHex);
      const cp = safeParseAndAudit(opts.cHex);
      if (bp.error || cp.error) {
        setProof({
          status: 'ERROR',
          abi: opts.abi,
          domain: opts.abi,
          elapsedMs: 0,
          z3Result: 'n/a',
          summary: bp.error ?? cp.error ?? 'invalid hex words',
          details: [],
          baselinePaths: 0,
          candidatePaths: 0,
          secretBranches: [],
          baselineSpBalanced: true,
          candidateSpBalanced: true,
        });
        return;
      }

      setZ3Status('solving');
      const res = await proveArm64Equivalence({
        baselineWords: bp.words,
        candidateWords: cp.words,
        abi: opts.abi,
        inRw: opts.inRw,
        secretX2: opts.secretX2,
        x2IsBuf: opts.x2IsBuf ?? false,
      });
      if (myId !== runIdRef.current) return;
      setProof(res);
      setZ3Status('ready');
    },
    [],
  );

  useEffect(() => {
    let cancelled = false;
    initZ3Wasm()
      .then(() => {
        if (cancelled) return;
        setZ3Status('ready');
        void runProof({
          bHex: activePreset.baselineWords,
          cHex: activePreset.candidateWords,
          abi: activePreset.abi,
          inRw: activePreset.inRw,
          secretX2: activePreset.secretX2,
          x2IsBuf: Boolean(activePreset.x2IsBuf),
        });
      })
      .catch((err) => {
        if (cancelled) return;
        setZ3Status('error');
        setProof({
          status: 'ERROR',
          abi: activePreset.abi,
          domain: activePreset.domainLabel,
          elapsedMs: 0,
          z3Result: 'n/a',
          summary: err instanceof Error ? err.message : 'failed to boot z3-wasm',
          details: [],
          baselinePaths: 0,
          candidatePaths: 0,
          secretBranches: [],
          baselineSpBalanced: true,
          candidateSpBalanced: true,
        });
      });
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const selectPreset = useCallback(
    (preset: Preset) => {
      setSelectedPresetId(preset.id);
      setBaselineLabel(preset.baselineLabel);
      setCandidateLabel(preset.candidateLabel);
      setBaselineHex(preset.baselineWords);
      setCandidateHex(preset.candidateWords);
      setAbi(preset.abi);
      setInRw(preset.inRw);
      setSecretX2(preset.secretX2);
      setX2IsBuf(Boolean(preset.x2IsBuf));
      setIsMutated(false);
      setPatchError(null);
      const bp = safeParseAndAudit(preset.baselineWords);
      const cp = safeParseAndAudit(preset.candidateWords);
      if (bp.words.length > 0 && cp.words.length > 0) {
        setPatchText(formatSurgicalPatch(computeMinimalPatch(bp.words, cp.words)));
      }
      setBridgeDudect(null);
      setBridgeError(null);
      void runProof({
        bHex: preset.baselineWords,
        cHex: preset.candidateWords,
        abi: preset.abi,
        inRw: preset.inRw,
        secretX2: preset.secretX2,
        x2IsBuf: Boolean(preset.x2IsBuf),
      });
    },
    [runProof],
  );

  const handleInjectBug = () => {
    if (candidateParsed.words.length < 2) return;
    const mutated = mutateOneInstruction(candidateParsed.words);
    setCandidateHex(mutated);
    setIsMutated(true);
    void runProof({
      bHex: baselineHex,
      cHex: mutated,
      abi,
      inRw,
      secretX2,
      x2IsBuf,
    });
  };

  const handleReset = () => selectPreset(activePreset);

  const handleSyncPatchFromDiff = useCallback(() => {
    setPatchError(null);
    if (baselineParsed.words.length === 0 || candidateParsed.words.length === 0) {
      setPatchError('both baseline and candidate must be valid ARM64 word streams');
      return;
    }
    setPatchText(formatSurgicalPatch(computeMinimalPatch(baselineParsed.words, candidateParsed.words)));
  }, [baselineParsed.words, candidateParsed.words]);

  const handleTogglePatchDrawer = useCallback(() => {
    setShowPatchDrawer((prev) => {
      const next = !prev;
      if (next && !patchText.trim() && baselineParsed.words.length > 0 && candidateParsed.words.length > 0) {
        setPatchText(formatSurgicalPatch(computeMinimalPatch(baselineParsed.words, candidateParsed.words)));
      }
      setPatchError(null);
      return next;
    });
  }, [patchText, baselineParsed.words, candidateParsed.words]);

  const handleApplySurgicalPatch = useCallback(
    (overrideText?: string, overrideBaseHex?: string, overrideAbi?: ProofAbi) => {
      const textToUse = overrideText ?? patchText;
      const baseToUse = overrideBaseHex ?? baselineHex;
      const abiToUse = overrideAbi ?? abi;
      const bp = safeParseAndAudit(baseToUse);
      if (bp.error || bp.words.length === 0) {
        setPatchError(bp.error ?? 'baseline is not valid ARM64 hex');
        return;
      }
      const parsed = parseSurgicalPatch(textToUse);
      if (!parsed.patch) {
        setPatchError(parsed.error ?? 'invalid PATCH syntax');
        return;
      }
      const applied = applySurgicalPatch(bp.words, parsed.patch);
      if (!applied.words) {
        setPatchError(applied.error ?? 'patch out of bounds');
        return;
      }
      const nextCandHex = formatWordsHex(applied.words);
      setPatchError(null);
      setCandidateHex(nextCandHex);
      setIsMutated(true);
      void runProof({
        bHex: baseToUse,
        cHex: nextCandHex,
        abi: abiToUse,
        inRw,
        secretX2,
        x2IsBuf,
      });
    },
    [patchText, baselineHex, abi, inRw, secretX2, x2IsBuf, runProof],
  );

  const handleLoadExp70AmsExample = useCallback(() => {
    const ams = PRESETS.find((p) => p.id === 'macos_ams_scalar_superopt');
    if (!ams) return;
    const exp70Patch = 'PATCH 2 3\n1a9f3000\nEND';
    setSelectedPresetId(ams.id);
    setBaselineLabel(ams.baselineLabel);
    setCandidateLabel('exp70 zero-shot PATCH (cset w0, hs)');
    setBaselineHex(ams.baselineWords);
    setAbi(ams.abi);
    setInRw(ams.inRw);
    setSecretX2(ams.secretX2);
    setPatchText(exp70Patch);
    setShowPatchDrawer(true);
    setBridgeDudect(null);
    setBridgeError(null);
    handleApplySurgicalPatch(exp70Patch, ams.baselineWords, ams.abi);
  }, [handleApplySurgicalPatch]);

  const loadMachOBuffer = useCallback((buf: ArrayBuffer, filename: string) => {
    try {
      const parsed = parseMachOObject(buf, filename);
      setParsedObj(parsed);
      setMachoError(null);
      setPatchResult(null);
      setPatchingStatus(null);
      const preferred =
        parsed.symbols.find((s) => /_Cipher|verify|_fe_cswap/i.test(s.name)) ?? parsed.symbols[0] ?? null;
      setSelectedSymName(preferred?.name ?? null);
    } catch (err) {
      setMachoError(err instanceof Error ? err.message : String(err));
      setParsedObj(null);
      setPatchResult(null);
      setSelectedSymName(null);
    }
  }, []);

  const handleAutoPatchMachO = useCallback(async () => {
    if (!parsedObj || z3Status === 'loading') return;
    setPatchingStatus('scanning leaf symbols with z3-wasm...');
    setPatchResult(null);
    setBridgeOptRes(null);
    try {
      const res = await autoPatchMachOWithZ3(parsedObj, (msg) => setPatchingStatus(msg));
      setPatchResult(res);
    } catch (err) {
      setMachoError(err instanceof Error ? err.message : String(err));
    } finally {
      setPatchingStatus(null);
    }
  }, [parsedObj, z3Status]);

  const handleConnectBridge = useCallback(async () => {
    if (bridge) {
      setBridge(null);
      setBridgeStatus('idle');
      setBridgeDudect(null);
      setBridgeOptRes(null);
      setBridgeError(null);
      return;
    }
    let token = loadStoredBridgeToken();
    if (!token) {
      const entered = window.prompt(
        'Enter the per-launch session token printed by `./anc bridge` (stored locally in this browser):',
        '',
      );
      if (!entered || !entered.trim()) {
        setBridgeError('Bridge connection cancelled (session token required).');
        return;
      }
      token = entered.trim();
      saveStoredBridgeToken(token);
    }
    setBridgeStatus('connecting');
    setBridgeError(null);
    try {
      const hs = await connectLocalBridge(token);
      setBridge(hs);
      setBridgeStatus('connected');
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      if (msg.includes('401')) {
        saveStoredBridgeToken('');
        const retry = window.prompt(
          'Saved bridge token was rejected (401). Paste the current token from `./anc bridge`:',
          '',
        );
        if (retry && retry.trim()) {
          saveStoredBridgeToken(retry.trim());
          try {
            const hs = await connectLocalBridge(retry.trim());
            setBridge(hs);
            setBridgeStatus('connected');
            return;
          } catch (err2) {
            setBridge(null);
            setBridgeStatus('offline');
            setBridgeError(err2 instanceof Error ? err2.message : String(err2));
            return;
          }
        }
      }
      setBridge(null);
      setBridgeStatus('offline');
      setBridgeError(
        msg.includes('401')
          ? 'Bridge rejected session token (401). Click connect again to enter the current token.'
          : 'Local daemon not detected on 127.0.0.1:8765. Start with `./anc bridge`.',
      );
    }
  }, [bridge]);

  const handleRunBridgeDudect = useCallback(async () => {
    if (!bridge || abi === 'audit_only' || abi === 'region') return;
    setBridgeBusy('running native MAP_JIT + dudect on local Apple Silicon...');
    setBridgeError(null);
    try {
      const rec = await runBridgeDudect(bridge, {
        candidateWordsHex: candidateHex,
        baselineWordsHex: baselineHex,
        abi: abi === 'loop_ind' ? 'mem64' : abi,
        inRw,
        secretX2,
        name: activePreset.id,
      });
      setBridgeDudect(rec);
    } catch (err) {
      setBridgeError(err instanceof Error ? err.message : String(err));
    } finally {
      setBridgeBusy(null);
    }
  }, [bridge, abi, candidateHex, baselineHex, inRw, secretX2, activePreset.id]);

  const handleBridgeOptMachO = useCallback(async () => {
    if (!bridge || !parsedObj) return;
    setPatchingStatus('running local Apple Silicon ./anc opt + dudect...');
    setBridgeOptRes(null);
    setBridgeError(null);
    try {
      const res = await runBridgeOptMachO(bridge, parsedObj.filename, parsedObj.rawBytes, true);
      setBridgeOptRes(res);
    } catch (err) {
      setBridgeError(err instanceof Error ? err.message : String(err));
    } finally {
      setPatchingStatus(null);
    }
  }, [bridge, parsedObj]);

  const loadSampleObj = useCallback(
    async (url: string, label: string) => {
      setLoadingSample(label);
      setMachoError(null);
      try {
        const resp = await fetch(url);
        if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${url}`);
        const buf = await resp.arrayBuffer();
        loadMachOBuffer(buf, label);
      } catch (err) {
        setMachoError(err instanceof Error ? err.message : String(err));
      } finally {
        setLoadingSample(null);
      }
    },
    [loadMachOBuffer],
  );

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || e.metaKey || e.ctrlKey || e.altKey) {
        return;
      }
      if (e.key === '1') setActiveTab('prover');
      else if (e.key === '2') setActiveTab('macho');
      else if (e.key === '3') setActiveTab('ane');
      else if (e.key === '4') setActiveTab('sci');
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  useEffect(() => {
    if (activeTab === 'macho' && !parsedObj && !loadingSample) {
      void loadSampleObj(SAMPLE_OBJECTS[0].url, SAMPLE_OBJECTS[0].label);
    }
  }, [activeTab, parsedObj, loadingSample, loadSampleObj]);

  const handleFileDrop = async (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (!file) return;
    loadMachOBuffer(await file.arrayBuffer(), file.name);
  };

  const handleFileInput = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    loadMachOBuffer(await file.arrayBuffer(), file.name);
  };

  const sendSymbolToProver = (sym: MachOSymbol, target: 'baseline' | 'candidate') => {
    const label = `${parsedObj?.filename ?? 'obj'}::${sym.name} (${sym.size}B)`;
    if (target === 'baseline') {
      setBaselineLabel(label);
      setBaselineHex(sym.wordsHex);
    } else {
      setCandidateLabel(label);
      setCandidateHex(sym.wordsHex);
    }
    const nextAbi: ProofAbi = abi === 'audit_only' ? 'mem64' : abi;
    setAbi(nextAbi);
    setActiveTab('prover');
    void runProof({
      bHex: target === 'baseline' ? sym.wordsHex : baselineHex,
      cHex: target === 'candidate' ? sym.wordsHex : candidateHex,
      abi: nextAbi,
      inRw,
      secretX2,
      x2IsBuf,
    });
  };

  const sendRegionToProver = (sym: MachOSymbol, region: ScannedRegion) => {
    const baseHex = formatWordsHex(region.words);
    const firstWin = region.wins[0] ?? null;
    const candWords = firstWin ? firstWin.optimizedRegionWords : region.words;
    const candHex = formatWordsHex(candWords);
    const spanTag = `+0x${region.startByte.toString(16)}..+0x${region.endByte.toString(16)}`;
    setBaselineLabel(`${sym.name} region #${region.index + 1} [${spanTag}] (${region.words.length}i)`);
    setCandidateLabel(
      firstWin
        ? `${firstWin.passName} (${firstWin.summary})`
        : `${sym.name} region #${region.index + 1} candidate`,
    );
    setBaselineHex(baseHex);
    setCandidateHex(candHex);
    setAbi('region');
    setInRw(false);
    setSecretX2(false);
    setX2IsBuf(false);
    setIsMutated(Boolean(firstWin));
    setActiveTab('prover');
    void runProof({
      bHex: baseHex,
      cHex: candHex,
      abi: 'region',
      inRw: false,
      secretX2: false,
      x2IsBuf: false,
    });
  };

  const baseBytes = baselineParsed.audit?.bytes ?? 0;
  const candBytes = candidateParsed.audit?.bytes ?? 0;
  const sizeDeltaPct = baseBytes > 0 ? ((candBytes - baseBytes) / baseBytes) * 100 : 0;

  const baseSecretOffs = useMemo(
    () => new Set(proof?.secretBranches.filter((b) => b.side === 'baseline').map((b) => b.offset) ?? []),
    [proof],
  );
  const candSecretOffs = useMemo(
    () => new Set(proof?.secretBranches.filter((b) => b.side === 'candidate').map((b) => b.offset) ?? []),
    [proof],
  );

  const machoAudits = useMemo(() => {
    if (!parsedObj) return new Map<string, StaticAuditSummary>();
    const map = new Map<string, StaticAuditSummary>();
    for (const sym of parsedObj.symbols) {
      map.set(sym.name, auditArm64Static(disassembleArm64(sym.words)));
    }
    return map;
  }, [parsedObj]);

  const selectedMachOSym = useMemo(
    () => parsedObj?.symbols.find((s) => s.name === selectedSymName) ?? null,
    [parsedObj, selectedSymName],
  );
  const selectedMachOAudit = selectedMachOSym ? machoAudits.get(selectedMachOSym.name) ?? null : null;
  const selectedMachORegions = useMemo(
    () =>
      selectedMachOSym
        ? scanStraightLineRegions(selectedMachOSym.words, new Set(selectedMachOSym.relocOffsets ?? []))
        : [],
    [selectedMachOSym],
  );

  const hasAlert =
    proof?.status === 'COUNTEREXAMPLE' ||
    proof?.status === 'ERROR' ||
    (proof?.secretBranches.length ?? 0) > 0;

  const verdictStamp = !proof
    ? '[booting]'
    : proof.status === 'PROVED' && proof.secretBranches.length === 0
      ? '[proved · unsat]'
      : proof.status === 'PROVED' && proof.secretBranches.length > 0
        ? '[! equiv · secret branch]'
        : proof.status === 'COUNTEREXAMPLE'
          ? '[! refuted · sat]'
          : proof.status === 'UNSUPPORTED'
            ? '[static isa audit]'
            : '[! error]';

  return (
    <div className="shell">
      <header className="topbar">
        <div className="brand">
          <h1 className="brand-name">finiteloop</h1>
          <span className="brand-meta">arm64 · z3-wasm</span>
        </div>

        <nav className="nav-tabs" role="tablist" aria-label="Workspace mode">
          <button
            className={`nav-tab ${activeTab === 'prover' ? 'active' : ''}`}
            onClick={() => setActiveTab('prover')}
            role="tab"
            aria-selected={activeTab === 'prover'}
          >
            [1] prover
          </button>
          <button
            className={`nav-tab ${activeTab === 'macho' ? 'active' : ''}`}
            onClick={() => setActiveTab('macho')}
            role="tab"
            aria-selected={activeTab === 'macho'}
          >
            [2] object .o
          </button>
          <button
            className={`nav-tab ${activeTab === 'ane' ? 'active' : ''}`}
            onClick={() => setActiveTab('ane')}
            role="tab"
            aria-selected={activeTab === 'ane'}
          >
            [3] ane lab
          </button>
          <button
            className={`nav-tab ${activeTab === 'sci' ? 'active' : ''}`}
            onClick={() => setActiveTab('sci')}
            role="tab"
            aria-selected={activeTab === 'sci'}
          >
            [4] sci-audit
          </button>
        </nav>

        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <button
            className="btn btn-ghost"
            style={{ fontSize: 11.5, padding: '3px 8px' }}
            onClick={() => void handleConnectBridge()}
            title="Optional local Apple Silicon bridge (`./anc bridge` on 127.0.0.1:8765) for live MAP_JIT + dudect"
          >
            {bridgeStatus === 'connecting'
              ? 'm1 bridge [probing]'
              : bridge
                ? `m1 bridge [${bridge.chip_isa.toLowerCase()} · connected]`
                : bridgeStatus === 'offline'
                  ? 'm1 bridge [offline · retry]'
                  : 'm1 bridge [connect]'}
          </button>
          <div className={`engine-status ${z3Status === 'solving' || z3Status === 'loading' ? 'busy' : ''}`}>
            z3 4.16{' '}
            {z3Status === 'loading'
              ? '[booting]'
              : z3Status === 'solving'
                ? '[solving]'
                : z3Status === 'ready'
                  ? '[ready]'
                  : '[err]'}
          </div>
        </div>
      </header>

      {activeTab === 'prover' ? (
        <>
          {/* Single clean preset bar + primary actions */}
          <div className="preset-bar">
            <div className="preset-picker">
              <label className="field-label" htmlFor="preset-select">
                preset ({activeIndex + 1}/{PRESETS.length}):
              </label>
              <select
                id="preset-select"
                className="preset-select"
                value={selectedPresetId}
                onChange={(e) => {
                  const found = PRESETS.find((p) => p.id === e.target.value);
                  if (found) selectPreset(found);
                }}
              >
                {PRESETS.map((p) => (
                  <option key={p.id} value={p.id}>
                    {PRESET_OPTIONS[p.id] ?? p.title}
                  </option>
                ))}
              </select>
            </div>

            <div className="action-row">
              <button
                className="btn btn-primary"
                disabled={z3Status === 'solving' || z3Status === 'loading'}
                onClick={() => void runProof({ bHex: baselineHex, cHex: candidateHex, abi, inRw, secretX2, x2IsBuf })}
              >
                re-prove
              </button>
              {abi !== 'audit_only' && (
                <button
                  className="btn"
                  disabled={z3Status === 'solving' || z3Status === 'loading'}
                  onClick={handleInjectBug}
                >
                  inject 1-bit bug
                </button>
              )}
              {proof?.smt2Certificate && (
                <button
                  className="btn"
                  title="Download portable SMT-LIB2 v2.6 proof certificate for independent replay in bitwuzla, cvc5, or native z3"
                  onClick={() =>
                    triggerDownload(
                      proof.smt2Certificate!,
                      `finiteloop-${selectedPresetId}-${proof.z3Result}.smt2`,
                      'text/plain',
                    )
                  }
                >
                  export .smt2
                </button>
              )}
              {bridge && abi !== 'audit_only' && (
                <button
                  className="btn"
                  disabled={bridgeBusy !== null}
                  onClick={() => void handleRunBridgeDudect()}
                >
                  {bridgeBusy ? 'measuring m1...' : 'live m1 dudect'}
                </button>
              )}
              {isMutated && (
                <button className="btn btn-ghost" onClick={handleReset}>
                  reset
                </button>
              )}
            </div>
          </div>

          {/* Calm Verdict Surface */}
          <section className={`verdict-box ${hasAlert ? 'alert' : ''}`} aria-live="polite">
            <div className="verdict-head">
              <span className={`verdict-tag ${!hasAlert && proof?.status !== 'PROVED' ? 'muted' : ''}`}>
                {verdictStamp}
              </span>
              {isMutated && <span className="verdict-tag muted">[mutated]</span>}
              <h2 className="verdict-title">
                {proof ? proof.summary.replace(/`/g, '') : 'Initializing Z3 WebAssembly runtime...'}
              </h2>
            </div>

            <p className="verdict-note">
              {proof?.status === 'COUNTEREXAMPLE'
                ? 'Z3-Wasm disproved equivalence across the full bit-vector domain and synthesized a concrete failing input.'
                : (activePreset.notes ?? activePreset.subtitle).replace(/`/g, '')}
            </p>

            {proof?.loopInduction && (
              <div className="witness-box">
                <div className="witness-head">
                  [loop induction · O(1) symbolic] K={proof.loopInduction.baseTripCount} vs{' '}
                  {proof.loopInduction.candTripCount} · gcd={proof.loopInduction.gcdGroups} (
                  {proof.loopInduction.baseStepCopies}× vs {proof.loopInduction.candStepCopies}× macro-step) · ctr w
                  {proof.loopInduction.baseCtrReg}/w{proof.loopInduction.candCtrReg}
                  {proof.loopInduction.x2StrideBytes !== null
                    ? ` · RO x2 stride +${proof.loopInduction.x2StrideBytes}B`
                    : ''}
                </div>
                <div className="witness-grid">
                  {proof.loopInduction.obligations.map((ob) => (
                    <div key={ob.name} className="witness-line">
                      {ob.label}: <strong>{ob.z3Result.toUpperCase()}</strong> ({ob.elapsedMs.toFixed(1)}ms)
                    </div>
                  ))}
                </div>
              </div>
            )}

            {proof?.counterexample && (
              <div className="witness-box">
                <div className="witness-head">! z3 counterexample (sat witness)</div>
                <div className="witness-grid">
                  {proof.counterexample.inputs.map((inp) => (
                    <div key={inp.label} className="witness-line">
                      {inp.label}: <strong>{inp.value}</strong>
                    </div>
                  ))}
                  <div className="witness-line">
                    baseline: <strong>{proof.counterexample.baselineOut}</strong>
                  </div>
                  <div className="witness-line">
                    candidate: <strong>{proof.counterexample.candidateOut}</strong>
                  </div>
                </div>
              </div>
            )}

            {proof && proof.secretBranches.length > 0 && (
              <div className="witness-box">
                <div className="witness-head">
                  ! secret-dependent branch ({proof.secretBranches.length})
                </div>
                {proof.secretBranches.map((sb, i) => (
                  <div key={i} className="witness-line">
                    {sb.side} @ 0x{sb.offset.toString(16).padStart(3, '0')}{' '}
                    <strong>{sb.disasm.replace(/\t/g, ' ')}</strong> — {sb.witness}
                  </div>
                ))}
              </div>
            )}

            {bridgeError && (
              <div className="witness-box">
                <div className="witness-head">! local m1 bridge</div>
                <div className="witness-line">{bridgeError}</div>
              </div>
            )}

            {bridgeDudect && (
              <div className="witness-box">
                <div className="witness-head">
                  [{bridgeDudect.scope}] · {bridgeDudect.verdict} · {bridgeDudect.silicon}
                </div>
                <div className="witness-line">
                  dudect |t| ={' '}
                  <strong>
                    {bridgeDudect.welch_t !== null ? Math.abs(bridgeDudect.welch_t).toFixed(2) : 'n/a'}
                  </strong>{' '}
                  ({bridgeDudect.ct_silicon_pass ? 'PASS < 4.5' : 'FAIL'}) · z3{' '}
                  <strong>{bridgeDudect.z3_proved ? 'UNSAT' : 'n/a'}</strong> · cert{' '}
                  {bridgeDudect.certificate_sha256.slice(0, 12)} · {bridgeDudect.elapsed_ms.toFixed(0)}ms
                </div>
              </div>
            )}

            <div className="spec-line">
              <span className="spec-kv">
                <span className="spec-k">z3</span>
                <span className="spec-v">
                  {proof ? `${proof.elapsedMs.toFixed(1)}ms (${proof.z3Result})` : '—'}
                </span>
              </span>
              <span className="spec-kv">
                <span className="spec-k">size</span>
                <span className="spec-v">
                  {baseBytes}B -&gt; {candBytes}B ({sizeDeltaPct > 0 ? '+' : ''}
                  {sizeDeltaPct.toFixed(1)}%)
                </span>
              </span>
              <span className="spec-kv">
                <span className="spec-k">domain</span>
                <span className="spec-v">{proof?.domain ?? activePreset.domainLabel}</span>
              </span>
              <span className="spec-kv">
                <span className="spec-k">m1</span>
                <span className="spec-v">{activePreset.m1Summary.replace(/`/g, '')}</span>
              </span>
            </div>
          </section>

          {/* Progressive disclosure toggle for raw hex, surgical PATCH diff, & trust boundary */}
          <div className="advanced-bar">
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
              <button className="btn btn-ghost" onClick={() => setShowAdvanced((v) => !v)}>
                {showAdvanced ? '[-] hide raw hex & abi' : '[+] raw hex & abi options'}
              </button>
              <button className="btn btn-ghost" onClick={handleTogglePatchDrawer}>
                {showPatchDrawer ? '[-] hide surgical patch' : '[+] surgical patch diff'}
              </button>
              <button className="btn btn-ghost" onClick={() => setShowTrustDrawer((v) => !v)}>
                {showTrustDrawer ? '[-] hide trust boundary' : '[+] trust boundary'}
              </button>
            </div>
            <span>
              {proof && proof.abi !== 'audit_only'
                ? `paths ${proof.baselinePaths}/${proof.candidatePaths} · ${
                    proof.baselineSpBalanced && proof.candidateSpBalanced ? 'sp balanced' : 'sp unbalanced'
                  }${proof.smt2Logic ? ` · ${proof.smt2Logic}` : ''}`
                : 'static isa audit'}
            </span>
          </div>

          {showTrustDrawer && (
            <div className="trust-drawer" role="region" aria-label="Trust boundary and explicit departures">
              <div className="patch-drawer-head">
                <div>
                  <span style={{ color: 'var(--ink-strong)', fontWeight: 500 }}>
                    trust boundary &amp; explicit departures
                  </span>{' '}
                  <span style={{ color: 'var(--ink-muted)' }}>
                    ({TRUST_BOUNDARY.schema} · {TRUST_BOUNDARY.referenceDoc})
                  </span>
                </div>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
                  {proof?.smt2Certificate && (
                    <button
                      className="btn btn-primary"
                      onClick={() =>
                        triggerDownload(
                          proof.smt2Certificate!,
                          `finiteloop-${selectedPresetId}-${proof.z3Result}.smt2`,
                          'text/plain',
                        )
                      }
                    >
                      download .smt2 cert
                    </button>
                  )}
                  <button
                    className="btn btn-ghost"
                    onClick={() =>
                      triggerDownload(
                        JSON.stringify(
                          {
                            ...TRUST_BOUNDARY,
                            active_proof: proof
                              ? {
                                  preset: selectedPresetId,
                                  abi: proof.abi,
                                  in_rw: inRw,
                                  secret_x2: secretX2,
                                  domain: proof.domain,
                                  z3_result: proof.z3Result,
                                  smt2_logic: proof.smt2Logic ?? null,
                                }
                              : null,
                          },
                          null,
                          2,
                        ),
                        `finiteloop-trust-boundary.json`,
                        'application/json',
                      )
                    }
                  >
                    trust-boundary.json
                  </button>
                </div>
              </div>

              <div className="trust-summary-strip">
                <span>
                  <strong>dual-solver:</strong> {TRUST_BOUNDARY.dualSolverAudit}
                </span>
                <span>
                  <strong>silicon fuzz:</strong> {TRUST_BOUNDARY.hardwareFuzzing}
                </span>
                {proof?.smt2Certificate && (
                  <span>
                    <strong>replay:</strong>{' '}
                    <code>
                      bitwuzla finiteloop-{selectedPresetId}-{proof.z3Result}.smt2
                    </code>
                  </span>
                )}
              </div>

              <div className="trust-grid">
                <div>
                  <div className="trust-col-head">[proved inside tcb]</div>
                  {TRUST_BOUNDARY.formallyProved.map((item) => {
                    const isActive = item.id === abi || item.id === 'ct_static';
                    return (
                      <div key={item.id} className={`trust-item ${isActive ? 'active' : ''}`}>
                        <div className="trust-item-title">
                          {item.label} {isActive ? '· active' : ''}
                        </div>
                        <div className="trust-item-desc">{item.detail}</div>
                      </div>
                    );
                  })}
                </div>
                <div>
                  <div className="trust-col-head">[explicit departures · out of scope]</div>
                  {TRUST_BOUNDARY.explicitDepartures.map((dep) => (
                    <div key={dep.title} className="trust-item">
                      <div className="trust-item-title">{dep.title}</div>
                      <div className="trust-item-desc">{dep.detail}</div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}

          {showPatchDrawer && (
            <div className="patch-drawer">
              <div className="patch-drawer-head">
                <span>surgical patch protocol (applied to baseline -&gt; candidate + z3-wasm proof)</span>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
                  <button
                    className="btn btn-primary"
                    disabled={z3Status === 'solving' || z3Status === 'loading'}
                    onClick={() => handleApplySurgicalPatch()}
                  >
                    apply patch &amp; prove
                  </button>
                  <button className="btn" onClick={handleSyncPatchFromDiff}>
                    sync from diff
                  </button>
                  <button
                    className="btn btn-ghost"
                    disabled={z3Status === 'solving' || z3Status === 'loading'}
                    onClick={handleLoadExp70AmsExample}
                  >
                    load exp70 ams win
                  </button>
                </div>
              </div>
              <textarea
                className="patch-textarea"
                rows={3}
                spellCheck={false}
                value={patchText}
                onChange={(e) => {
                  setPatchText(e.target.value);
                  setPatchError(null);
                }}
                placeholder={'PATCH 0 2\nf100101f\nEND'}
                aria-label="Surgical PATCH block"
              />
              {patchError && <div className="patch-error">! {patchError}</div>}
            </div>
          )}

          {showAdvanced && (
            <div className="advanced-controls">
              <label htmlFor="abi-select">abi:</label>
              <select
                id="abi-select"
                className="select-mono"
                value={abi}
                onChange={(e) => setAbi(e.target.value as ProofAbi)}
              >
                <option value="mem64">mem64 (x0/x1 64B + sp)</option>
                <option value="scalar">scalar (x0..x5 -&gt; x0)</option>
                <option value="neon">neon (v0..v3 -&gt; v0)</option>
                <option value="loop_ind">loop_ind (O(1) lockstep induction)</option>
                <option value="region">region (straight-line full state)</option>
                <option value="audit_only">static-isa-only</option>
              </select>
              {(abi === 'mem64' || abi === 'loop_ind' || abi === 'region') && (
                <>
                  <label className="check-mono">
                    <input type="checkbox" checked={inRw} onChange={(e) => setInRw(e.target.checked)} />
                    in_rw
                  </label>
                  {abi === 'mem64' && (
                    <label className="check-mono">
                      <input type="checkbox" checked={secretX2} onChange={(e) => setSecretX2(e.target.checked)} />
                      secret_x2
                    </label>
                  )}
                  <label className="check-mono">
                    <input type="checkbox" checked={x2IsBuf} onChange={(e) => setX2IsBuf(e.target.checked)} />
                    x2_is_buf
                  </label>
                </>
              )}
              <button className="btn btn-ghost" onClick={handleReset}>
                reset preset
              </button>
            </div>
          )}

          {/* Airy Side-by-Side ARM64 Disassembly */}
          <div className="split-grid">
            <DisasmPane
              title={baselineLabel}
              hexValue={baselineHex}
              onHexChange={(v) => setBaselineHex(v)}
              showHex={showAdvanced}
              audit={baselineParsed.audit}
              parseError={baselineParsed.error}
              secretBranchOffs={baseSecretOffs}
            />
            <DisasmPane
              title={candidateLabel}
              hexValue={candidateHex}
              onHexChange={(v) => {
                setCandidateHex(v);
                setIsMutated(true);
              }}
              showHex={showAdvanced}
              audit={candidateParsed.audit}
              parseError={candidateParsed.error}
              secretBranchOffs={candSecretOffs}
              sizeDeltaPct={sizeDeltaPct}
            />
          </div>
        </>
      ) : (
        <section>
          <div
            className={`drop-box ${isDragging ? 'dragging' : ''}`}
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={(e) => void handleFileDrop(e)}
          >
            <div>
              <div style={{ fontWeight: 500, color: 'var(--ink-strong)' }}>
                Drop an ARM64 Mach-O or Linux ELF64 .o file (parsed locally in browser)
              </div>
              <div style={{ fontSize: 12, color: 'var(--ink-muted)' }}>
                Inspects executable symbols for secret branches, S-box loads, udiv, and stack spills — then auto-patches &amp; proves replacements via Z3-Wasm.
              </div>
            </div>

            <div className="action-row">
              <button className="btn btn-primary" onClick={() => fileInputRef.current?.click()}>
                open .o file
              </button>
              <input
                ref={fileInputRef}
                type="file"
                accept=".o"
                style={{ display: 'none' }}
                onChange={(e) => void handleFileInput(e)}
              />
              {SAMPLE_OBJECTS.map((s) => (
                <button
                  key={s.id}
                  className="btn"
                  disabled={loadingSample !== null}
                  onClick={() => void loadSampleObj(s.url, s.label)}
                >
                  {loadingSample === s.label ? '...' : s.label}
                </button>
              ))}
            </div>
          </div>

          {machoError && (
            <div className="witness-box" style={{ marginBottom: 18 }}>
              <div className="witness-head">! mach-o parse error</div>
              <div className="witness-line">{machoError}</div>
            </div>
          )}

          {parsedObj && (
            <>
              {/* In-Browser Z3-Wasm Mach-O Auto-Patcher Strip */}
              <div className="verdict-box" style={{ marginBottom: 18 }}>
                <div
                  style={{
                    display: 'flex',
                    flexWrap: 'wrap',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    gap: 12,
                  }}
                >
                  <div>
                    <div className="verdict-head" style={{ marginBottom: 2 }}>
                      <span className="verdict-tag">
                        {patchingStatus
                          ? '[z3 patching]'
                          : patchResult && patchResult.patched.length > 0
                            ? `[patched ${patchResult.patched.length} sym${patchResult.patched.length === 1 ? '' : 's'} · -${patchResult.totalSavedBytes}B]`
                            : patchResult
                              ? '[0 patchable wins]'
                              : '[in-browser binary rewriter]'}
                      </span>
                      <span className="verdict-title">
                        {patchingStatus ??
                          (patchResult && patchResult.patched.length > 0
                            ? `${patchResult.outputFilename} verified bit-exact by Z3-Wasm in ${patchResult.totalElapsedMs.toFixed(0)}ms`
                            : patchResult
                              ? `Scanned ${patchResult.scannedSymbols} reloc-free leaves in ${patchResult.totalElapsedMs.toFixed(0)}ms; no smaller CT template matched.`
                              : `Scan ${parsedObj.filename} leaf symbols, formally prove replacements in Z3-Wasm, and download a patched .o`)}
                      </span>
                    </div>
                    {patchResult && patchResult.patched.length > 0 && (
                      <div style={{ fontSize: 11.5, color: 'var(--ink-muted)', marginTop: 4 }}>
                        {patchResult.patched
                          .map((p) => `${p.symbol} (${p.oldBytes}B -> ${p.newBytes}B, ${p.deltaPct.toFixed(1)}%)`)
                          .join(' · ')}{' '}
                        · sha256 {patchResult.outputSha256.slice(0, 12)}
                      </div>
                    )}
                    {bridgeOptRes && (
                      <div style={{ fontSize: 11.5, color: 'var(--ink-muted)', marginTop: 4 }}>
                        [{bridgeOptRes.scope}] · patched {bridgeOptRes.patchedSymbols} sym(s) · -{bridgeOptRes.savedBytes}B ·
                        sha256 {bridgeOptRes.outputSha256.slice(0, 12)}
                      </div>
                    )}
                    {bridgeError && (
                      <div style={{ fontSize: 11.5, color: 'var(--ink-muted)', marginTop: 4 }}>
                        ! {bridgeError}
                      </div>
                    )}
                  </div>

                  <div className="action-row">
                    <button
                      className="btn btn-primary"
                      disabled={patchingStatus !== null || z3Status === 'loading'}
                      onClick={() => void handleAutoPatchMachO()}
                    >
                      {patchingStatus ? 'proving...' : 'auto-patch with z3'}
                    </button>
                    {bridge && (
                      <button
                        className="btn"
                        disabled={patchingStatus !== null}
                        onClick={() => void handleBridgeOptMachO()}
                      >
                        m1 opt + dudect
                      </button>
                    )}
                    {bridgeOptRes && (
                      <>
                        <button
                          className="btn"
                          onClick={() =>
                            triggerDownload(
                              bridgeOptRes.outputBytes,
                              bridgeOptRes.outputFilename,
                              'application/octet-stream',
                            )
                          }
                        >
                          download m1 {bridgeOptRes.outputFilename}
                        </button>
                        <button
                          className="btn btn-ghost"
                          onClick={() =>
                            triggerDownload(
                              bridgeOptRes.manifestJson,
                              `${bridgeOptRes.outputFilename}.m1-cert.json`,
                              'application/json',
                            )
                          }
                        >
                          m1-cert.json
                        </button>
                      </>
                    )}
                    {patchResult?.patchedBytes && (
                      <>
                        <button
                          className="btn"
                          onClick={() =>
                            triggerDownload(
                              patchResult.patchedBytes!,
                              patchResult.outputFilename,
                              'application/octet-stream',
                            )
                          }
                        >
                          download {patchResult.outputFilename}
                        </button>
                        <button
                          className="btn btn-ghost"
                          onClick={() =>
                            triggerDownload(
                              patchResult.manifestJson,
                              `${patchResult.outputFilename}.proof.json`,
                              'application/json',
                            )
                          }
                        >
                          proof.json
                        </button>
                      </>
                    )}
                  </div>
                </div>
              </div>

              <div className="macho-grid">
                <div className="sym-col">
                  <div className="pane-head">
                    <span className="pane-label">
                      {parsedObj.filename} [{parsedObj.format}]
                    </span>
                    <span className="pane-stats">
                      {parsedObj.symbols.length} syms · {(parsedObj.textSize / 1024).toFixed(1)}KB
                    </span>
                  </div>
                  <div className="sym-scroll">
                    {parsedObj.symbols.map((sym) => {
                      const aud = machoAudits.get(sym.name);
                      const active = selectedSymName === sym.name;
                      const patchedRec = patchResult?.patched.find((p) => p.symbol === sym.name);
                      const flags: string[] = [];
                      if (patchedRec) {
                        flags.push(`patched ${patchedRec.deltaPct.toFixed(0)}%`);
                      } else {
                        if ((aud?.tableLoads ?? 0) > 0) flags.push(`${aud!.tableLoads} s-box`);
                        if ((aud?.varTimeDivs ?? 0) > 0) flags.push(`${aud!.varTimeDivs} div`);
                        if ((aud?.branches ?? 0) > 0) flags.push(`${aud!.branches} br`);
                      }
                      const tag = patchedRec
                        ? `[+ ${flags[0]}]`
                        : flags.length > 0
                          ? `[! ${flags.join(', ')}]`
                          : 'ok';
                      return (
                        <button
                          key={sym.name}
                          className={`sym-row ${active ? 'active' : ''}`}
                          onClick={() => setSelectedSymName(sym.name)}
                        >
                          <span className="sym-name">{sym.name}</span>
                          <span className="sym-meta">
                            {sym.size}B · {tag}
                          </span>
                        </button>
                      );
                    })}
                  </div>
                </div>

                <div className="pane">
                  {selectedMachOSym && selectedMachOAudit ? (
                    <>
                      <div className="pane-head">
                        <div>
                          <span className="pane-label">{selectedMachOSym.name}</span>{' '}
                          <span className="pane-stats">
                            {selectedMachOSym.size}B · {selectedMachOSym.words.length} insns
                          </span>
                        </div>
                        <div className="action-row">
                          {(() => {
                            const pRec = patchResult?.patched.find((p) => p.symbol === selectedMachOSym.name);
                            if (!pRec?.smt2Certificate) return null;
                            return (
                              <button
                                className="btn btn-ghost"
                                onClick={() =>
                                  triggerDownload(
                                    pRec.smt2Certificate!,
                                    `${selectedMachOSym.name}.unsat.smt2`,
                                    'text/plain',
                                  )
                                }
                              >
                                .smt2 cert
                              </button>
                            );
                          })()}
                          <button className="btn" onClick={() => sendSymbolToProver(selectedMachOSym, 'baseline')}>
                            -&gt; baseline
                          </button>
                          <button
                            className="btn btn-primary"
                            onClick={() => sendSymbolToProver(selectedMachOSym, 'candidate')}
                          >
                            -&gt; candidate
                          </button>
                        </div>
                      </div>
                      {selectedMachORegions.length > 0 && (
                        <div
                          style={{
                            borderBottom: '1px solid var(--rule)',
                            padding: '8px 12px',
                            background: 'var(--bg)',
                            fontSize: 11.5,
                          }}
                        >
                          <div
                            style={{
                              display: 'flex',
                              justifyContent: 'space-between',
                              marginBottom: 6,
                              color: 'var(--ink-muted)',
                            }}
                          >
                            <span>
                              reloc-safe straight-line regions ({selectedMachORegions.length}) ·{' '}
                              {selectedMachORegions.reduce((acc, r) => acc + r.wins.length, 0)} FEAT_SHA3 win(s)
                            </span>
                            <span>
                              {(selectedMachOSym.relocOffsets?.length ?? 0) > 0
                                ? `${selectedMachOSym.relocOffsets!.length} reloc(s) fenced`
                                : 'reloc-free symbol'}
                            </span>
                          </div>
                          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                            {selectedMachORegions.slice(0, 8).map((reg) => (
                              <button
                                key={reg.index}
                                className={`btn ${reg.wins.length > 0 ? 'btn-primary' : 'btn-ghost'}`}
                                style={{ fontSize: 11, padding: '2px 7px' }}
                                title={
                                  reg.wins.length > 0
                                    ? reg.wins.map((w) => w.summary).join(' | ')
                                    : `Open +0x${reg.startByte.toString(16)}..+0x${reg.endByte.toString(16)} in straight-line Region Prover`
                                }
                                onClick={() => sendRegionToProver(selectedMachOSym, reg)}
                              >
                                R{reg.index + 1} +0x{reg.startByte.toString(16)} ({reg.words.length}i
                                {reg.wins.length > 0 ? ` · +${reg.wins.length} sha3` : ''}) -&gt; prove
                              </button>
                            ))}
                            {selectedMachORegions.length > 8 && (
                              <span style={{ color: 'var(--ink-muted)', alignSelf: 'center' }}>
                                +{selectedMachORegions.length - 8} more
                              </span>
                            )}
                          </div>
                        </div>
                      )}
                      <div className="disasm-scroll" style={{ maxHeight: 500 }}>
                        {selectedMachOAudit.lines.map((line) => (
                          <AsmLine
                            key={line.offset}
                            line={line}
                            showHex={false}
                            isFormalSecretBranch={false}
                          />
                        ))}
                      </div>
                    </>
                  ) : (
                    <div style={{ padding: 24, color: 'var(--ink-muted)' }}>Select a symbol to inspect.</div>
                  )}
                </div>
              </div>
            </>
          )}
        </section>
      )}

      {activeTab === 'ane' && (
        <section style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          <div className="pane">
            <div className="pane-head">
              <span className="pane-label">apple silicon ane · ozaki qf_bv exactness prover (z3-wasm)</span>
              <span className="pane-stats">
                {aneResult
                  ? `${aneResult.status.toLowerCase()} · ${aneResult.elapsedMs.toFixed(0)} ms`
                  : '2^-16 fixed-point · sticky +-2^15 · ties-away'}
              </span>
            </div>
            <div style={{ padding: 14, display: 'flex', flexDirection: 'column', gap: 12 }}>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                {ANE_OZAKI_PRESETS.map((p) => (
                  <button
                    key={p.id}
                    className="btn btn-ghost"
                    style={{ fontSize: 11.5 }}
                    title={p.note}
                    onClick={() => {
                      setAneCfg(p.config);
                      setAneBusy(true);
                      void proveAneOzakiWasm(p.config).then((r) => {
                        setAneResult(r);
                        setAneBusy(false);
                      });
                    }}
                  >
                    {p.label}
                  </button>
                ))}
              </div>

              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(110px, 1fr))', gap: 10 }}>
                <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 11.5, color: 'var(--ink-muted)' }}>
                  vector k
                  <input
                    type="number"
                    min={1}
                    max={4096}
                    value={aneCfg.k}
                    onChange={(e) => setAneCfg({ ...aneCfg, k: Number(e.target.value) || 1 })}
                    className="hex-input"
                    style={{ minHeight: 30, padding: '4px 8px' }}
                  />
                </label>
                <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 11.5, color: 'var(--ink-muted)' }}>
                  |x| max
                  <input
                    type="number"
                    min={1}
                    max={65535}
                    value={aneCfg.maxAbs}
                    onChange={(e) => setAneCfg({ ...aneCfg, maxAbs: Number(e.target.value) || 1 })}
                    className="hex-input"
                    style={{ minHeight: 30, padding: '4px 8px' }}
                  />
                </label>
                <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 11.5, color: 'var(--ink-muted)' }}>
                  radix B (2^b)
                  <input
                    type="number"
                    min={2}
                    max={64}
                    value={aneCfg.radix}
                    onChange={(e) => setAneCfg({ ...aneCfg, radix: Number(e.target.value) || 2 })}
                    className="hex-input"
                    style={{ minHeight: 30, padding: '4px 8px' }}
                  />
                </label>
                <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 11.5, color: 'var(--ink-muted)' }}>
                  slices S
                  <input
                    type="number"
                    min={1}
                    max={12}
                    value={aneCfg.numSlices}
                    onChange={(e) => setAneCfg({ ...aneCfg, numSlices: Number(e.target.value) || 1 })}
                    className="hex-input"
                    style={{ minHeight: 30, padding: '4px 8px' }}
                  />
                </label>
                <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 11.5, color: 'var(--ink-muted)' }}>
                  tile_k
                  <input
                    type="number"
                    min={1}
                    max={4096}
                    value={aneCfg.tileK}
                    onChange={(e) => setAneCfg({ ...aneCfg, tileK: Number(e.target.value) || 1 })}
                    className="hex-input"
                    style={{ minHeight: 30, padding: '4px 8px' }}
                  />
                </label>
                <label style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 11.5, color: 'var(--ink-muted)' }}>
                  modulus q
                  <input
                    type="number"
                    min={0}
                    value={aneCfg.modulus ?? 0}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      setAneCfg({ ...aneCfg, modulus: v > 0 ? v : null });
                    }}
                    className="hex-input"
                    style={{ minHeight: 30, padding: '4px 8px' }}
                  />
                </label>
              </div>

              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, alignItems: 'center' }}>
                <button
                  className="btn"
                  disabled={aneBusy}
                  onClick={() => {
                    setAneBusy(true);
                    void proveAneOzakiWasm(aneCfg).then((r) => {
                      setAneResult(r);
                      setAneBusy(false);
                    });
                  }}
                >
                  {aneBusy ? 'solving qf_bv...' : 'prove exactness (z3-wasm)'}
                </button>
                <button
                  className="btn btn-ghost"
                  disabled={stickyBusy}
                  onClick={() => {
                    setStickyBusy(true);
                    void synthesizeStickyCancellationWasm(3).then((r) => {
                      setStickyResult(r);
                      setStickyBusy(false);
                    });
                  }}
                >
                  prove sticky k=3 unsat
                </button>
                <button
                  className="btn btn-ghost"
                  disabled={stickyBusy}
                  onClick={() => {
                    setStickyBusy(true);
                    void synthesizeStickyCancellationWasm(4).then((r) => {
                      setStickyResult(r);
                      setStickyBusy(false);
                    });
                  }}
                >
                  synthesize sticky k=4 (0 -&gt; +inf)
                </button>
                {aneResult?.smt2Certificate && (
                  <button
                    className="btn btn-ghost"
                    onClick={() => {
                      const blob = new Blob([aneResult.smt2Certificate!], { type: 'text/plain' });
                      const url = URL.createObjectURL(blob);
                      const a = document.createElement('a');
                      a.href = url;
                      a.download = `ane_ozaki_k${aneCfg.k}_r${aneCfg.radix}_s${aneCfg.numSlices}.smt2`;
                      a.click();
                      URL.revokeObjectURL(url);
                    }}
                  >
                    export .smt2
                  </button>
                )}
              </div>

              {aneResult && (
                <div className="witness-line" style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                  <div>
                    <strong>{aneResult.provedExact ? '[PROVED · UNSAT]' : `[! ${aneResult.status}]`}</strong>{' '}
                    {aneResult.summary}
                  </div>
                  {aneResult.obligations.map((ob) => (
                    <div key={ob.name} style={{ fontSize: 12, color: 'var(--ink-muted)' }}>
                      · {ob.name}: <code>{ob.status}</code> — {ob.detail}
                    </div>
                  ))}
                  {aneResult.counterexample && (
                    <div style={{ fontSize: 12 }}>
                      witness: <code>{aneResult.counterexample.detail}</code>
                    </div>
                  )}
                </div>
              )}

              {stickyResult && (
                <div className="witness-line" style={{ fontSize: 12 }}>
                  <strong>[{stickyResult.status}]</strong> {stickyResult.summary}
                  {stickyResult.x && stickyResult.w && (
                    <div style={{ marginTop: 4 }}>
                      <code>x = [{stickyResult.x.join(', ')}]</code> · <code>w = [{stickyResult.w.join(', ')}]</code>
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>

          <div className="pane">
            <div className="pane-head">
              <span className="pane-label">live apple m1 (h13 / t8103) hardware signature probes vs cpu fp16</span>
              <span className="pane-stats">ml-kem k=256 q=3329 · 0/65,536 mismatches · 11.81ms (2.48x cpu)</span>
            </div>
            <div style={{ overflowX: 'auto' }}>
              <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 12 }}>
                <thead>
                  <tr style={{ borderBottom: '1px solid var(--line)', textAlign: 'left', color: 'var(--ink-muted)' }}>
                    <th style={{ padding: '8px 12px' }}>probe</th>
                    <th style={{ padding: '8px 12px' }}>exact</th>
                    <th style={{ padding: '8px 12px' }}>ane oracle</th>
                    <th style={{ padding: '8px 12px' }}>cpu fp16</th>
                    <th style={{ padding: '8px 12px' }}>live m1 h13</th>
                  </tr>
                </thead>
                <tbody>
                  {aneProbes.map((row) => (
                    <tr key={row.id} style={{ borderBottom: '1px solid var(--line)' }} title={row.description}>
                      <td style={{ padding: '7px 12px', fontFamily: 'var(--mono)' }}>{row.label}</td>
                      <td style={{ padding: '7px 12px', fontFamily: 'var(--mono)' }}>{row.exactMath}</td>
                      <td style={{ padding: '7px 12px', fontFamily: 'var(--mono)' }}>
                        {row.aneOracleFloat} ({row.aneOracleU16})
                      </td>
                      <td style={{ padding: '7px 12px', fontFamily: 'var(--mono)', color: row.divergesFromCpu ? 'var(--ink-muted)' : undefined }}>
                        {row.cpuFp16Float} ({row.cpuFp16U16})
                      </td>
                      <td style={{ padding: '7px 12px', fontFamily: 'var(--mono)' }}>{row.measuredM1H13}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </section>
      )}

      {activeTab === 'sci' && (
        <section style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          <div className="pane">
            <div className="pane-head">
              <span className="pane-label">arm64 ieee-754 scientific correctness verifier (z3-wasm qf_bv)</span>
              <span className="pane-stats">
                {sciWasmResult
                  ? `${sciWasmResult.verdict.toLowerCase()} · ${sciWasmResult.elapsedMs.toFixed(0)} ms`
                  : `${activeSciPreset.domainLabel} · bit-exact binary64 + armv8-a fminnm/fcvtzs`}
              </span>
            </div>
            <div style={{ padding: 14, display: 'flex', flexDirection: 'column', gap: 12 }}>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                {SCI_AUDIT_PRESETS.map((p) => (
                  <button
                    key={p.id}
                    className={`btn ${sciPresetId === p.id ? 'btn-primary' : 'btn-ghost'}`}
                    style={{ fontSize: 11.5 }}
                    title={p.note}
                    onClick={() => {
                      setSciPresetId(p.id);
                      setSciBridgeMode(p.bridgeParams.mode);
                      setSciBridgeCode(p.bridgeParams.c_code);
                      setSciBridgeSpec(p.bridgeParams.spec ?? 'nan_propagates');
                      setSciBridgeRefFlags(p.bridgeParams.ref_flags ?? '-O2 -fno-fast-math');
                      setSciBridgeTgtFlags(p.bridgeParams.tgt_flags ?? '-O3 -ffast-math');
                      setSciBridgeNArgs(p.bridgeParams.n_fp_args);
                      setSciBridgeRetType(p.bridgeParams.ret_type);
                      setSciBridgeResult(null);
                      setSciBridgeError(null);
                      setSciWasmBusy(true);
                      void runSciAuditPresetWasm(p.id).then((r) => {
                        setSciWasmResult(r);
                        setSciWasmBusy(false);
                      });
                    }}
                  >
                    {p.label}
                  </button>
                ))}
              </div>

              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: 10 }}>
                <div style={{ border: '1px solid var(--border)', borderRadius: 6, padding: 10, background: 'var(--bg-elev)' }}>
                  <div style={{ fontSize: 11, color: 'var(--ink-muted)', marginBottom: 6 }}>
                    c source · {activeSciPreset.specOrDiff} ({activeSciPreset.domainLabel})
                  </div>
                  <pre style={{ margin: 0, fontSize: 11.5, whiteSpace: 'pre-wrap' }}>{activeSciPreset.cCode}</pre>
                </div>
                <div style={{ border: '1px solid var(--border)', borderRadius: 6, padding: 10, background: 'var(--bg-elev)' }}>
                  <div style={{ fontSize: 11, color: 'var(--ink-muted)', marginBottom: 6 }}>
                    {activeSciPreset.arm64TgtDisasm ? 'arm64 (-O2 ref vs -O3 -ffast-math tgt)' : 'arm64 disassembly (-O2)'}
                  </div>
                  <pre style={{ margin: 0, fontSize: 11.5, whiteSpace: 'pre-wrap' }}>
                    {activeSciPreset.arm64RefDisasm.join('\n')}
                    {activeSciPreset.arm64TgtDisasm ? `\n--- tgt (-O3 -ffast-math) ---\n${activeSciPreset.arm64TgtDisasm.join('\n')}` : ''}
                  </pre>
                </div>
              </div>

              <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
                <button
                  className="btn btn-primary"
                  disabled={sciWasmBusy}
                  onClick={() => {
                    setSciWasmBusy(true);
                    void runSciAuditPresetWasm(sciPresetId).then((r) => {
                      setSciWasmResult(r);
                      setSciWasmBusy(false);
                    });
                  }}
                >
                  {sciWasmBusy ? 'solving in z3-wasm…' : 'run z3-wasm ieee-754 proof'}
                </button>
                {sciWasmResult?.smt2Certificate && (
                  <button
                    className="btn btn-ghost"
                    style={{ fontSize: 11.5 }}
                    onClick={() =>
                      triggerDownload(
                        sciWasmResult.smt2Certificate!,
                        `finiteloop_sci_${sciWasmResult.presetId}.smt2`,
                        'text/plain',
                      )
                    }
                  >
                    download .smt2
                  </button>
                )}
                <span style={{ fontSize: 11.5, color: 'var(--ink-muted)' }}>{activeSciPreset.note}</span>
              </div>

              {sciWasmResult && (
                <div
                  style={{
                    border: `1px solid ${sciWasmResult.ok ? 'var(--ok, #22c55e)' : 'var(--err, #ef4444)'}`,
                    borderRadius: 6,
                    padding: 12,
                    background: 'var(--bg-elev)',
                    display: 'flex',
                    flexDirection: 'column',
                    gap: 8,
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
                    <strong style={{ fontSize: 12.5 }}>
                      {sciWasmResult.ok ? '[PASS] ' : '[WITNESS] '}
                      {sciWasmResult.verdict}
                    </strong>
                    <span style={{ fontSize: 11, color: 'var(--ink-muted)' }}>
                      {sciWasmResult.elapsedMs.toFixed(1)} ms
                      {sciWasmResult.concreteConfirmed !== undefined
                        ? ` · ieee-754 float64 confirmed: ${sciWasmResult.concreteConfirmed ? 'YES' : 'NO'}`
                        : ''}
                    </span>
                  </div>
                  <div style={{ fontSize: 12 }}>{sciWasmResult.summary}</div>
                  {sciWasmResult.inputs && (
                    <div style={{ fontFamily: 'var(--font-mono)', fontSize: 11.5, display: 'flex', flexDirection: 'column', gap: 3 }}>
                      {sciWasmResult.inputs.map((inp) => (
                        <div key={inp.name}>
                          {inp.name} = <code>{inp.val.bitsHex}</code> ({inp.val.kind}: {inp.val.valueRepr})
                        </div>
                      ))}
                      {sciWasmResult.refOutput && (
                        <div>
                          ref_out = <code>{sciWasmResult.refOutput.bitsHex}</code> ({sciWasmResult.refOutput.valueRepr})
                        </div>
                      )}
                      {sciWasmResult.tgtOutput && (
                        <div>
                          tgt_out = <code>{sciWasmResult.tgtOutput.bitsHex}</code> ({sciWasmResult.tgtOutput.kind}: {sciWasmResult.tgtOutput.valueRepr})
                        </div>
                      )}
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>

          <div className="pane">
            <div className="pane-head">
              <span className="pane-label">custom c sci-audit · apple clang + bitwuzla + live m1 confirmation (./anc bridge)</span>
              <span className="pane-stats">
                {bridge ? `bridge connected (${bridge.chip_isa})` : 'connect ./anc bridge :8765 to compile arbitrary C'}
              </span>
            </div>
            <div style={{ padding: 14, display: 'flex', flexDirection: 'column', gap: 10 }}>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10, alignItems: 'center' }}>
                <label style={{ fontSize: 11.5, color: 'var(--ink-muted)', display: 'flex', alignItems: 'center', gap: 6 }}>
                  mode
                  <select
                    className="hex-input"
                    style={{ minHeight: 28, padding: '2px 8px' }}
                    value={sciBridgeMode}
                    onChange={(e) => setSciBridgeMode(e.target.value as 'check-spec' | 'diff-c')}
                  >
                    <option value="check-spec">check-spec</option>
                    <option value="diff-c">diff-c (-O2 vs -ffast-math)</option>
                  </select>
                </label>
                {sciBridgeMode === 'check-spec' ? (
                  <label style={{ fontSize: 11.5, color: 'var(--ink-muted)', display: 'flex', alignItems: 'center', gap: 6 }}>
                    spec
                    <select
                      className="hex-input"
                      style={{ minHeight: 28, padding: '2px 8px' }}
                      value={sciBridgeSpec}
                      onChange={(e) => setSciBridgeSpec(e.target.value)}
                    >
                      <option value="nan_propagates">nan_propagates</option>
                      <option value="symmetric_2">symmetric_2</option>
                      <option value="finite_on_bounded">finite_on_bounded</option>
                      <option value="unit_interval">unit_interval</option>
                      <option value="no_nan_to_zero_int">no_nan_to_zero_int</option>
                      <option value="nonnegative">nonnegative</option>
                    </select>
                  </label>
                ) : (
                  <>
                    <label style={{ fontSize: 11.5, color: 'var(--ink-muted)', display: 'flex', alignItems: 'center', gap: 6 }}>
                      ref
                      <input
                        className="hex-input"
                        style={{ minHeight: 28, width: 170, padding: '2px 8px' }}
                        value={sciBridgeRefFlags}
                        onChange={(e) => setSciBridgeRefFlags(e.target.value)}
                      />
                    </label>
                    <label style={{ fontSize: 11.5, color: 'var(--ink-muted)', display: 'flex', alignItems: 'center', gap: 6 }}>
                      tgt
                      <input
                        className="hex-input"
                        style={{ minHeight: 28, width: 150, padding: '2px 8px' }}
                        value={sciBridgeTgtFlags}
                        onChange={(e) => setSciBridgeTgtFlags(e.target.value)}
                      />
                    </label>
                  </>
                )}
                <label style={{ fontSize: 11.5, color: 'var(--ink-muted)', display: 'flex', alignItems: 'center', gap: 6 }}>
                  fp args
                  <input
                    type="number"
                    min={1}
                    max={4}
                    className="hex-input"
                    style={{ minHeight: 28, width: 56, padding: '2px 6px' }}
                    value={sciBridgeNArgs}
                    onChange={(e) => setSciBridgeNArgs(Math.max(1, Math.min(4, Number(e.target.value) || 1)))}
                  />
                </label>
                <label style={{ fontSize: 11.5, color: 'var(--ink-muted)', display: 'flex', alignItems: 'center', gap: 6 }}>
                  ret
                  <select
                    className="hex-input"
                    style={{ minHeight: 28, padding: '2px 8px' }}
                    value={sciBridgeRetType}
                    onChange={(e) => setSciBridgeRetType(e.target.value)}
                  >
                    <option value="f64">f64</option>
                    <option value="f32">f32</option>
                    <option value="i32">i32</option>
                    <option value="u32">u32</option>
                  </select>
                </label>
              </div>

              <textarea
                className="hex-input"
                rows={4}
                style={{ width: '100%', fontFamily: 'var(--font-mono)', fontSize: 12, padding: 8 }}
                value={sciBridgeCode}
                onChange={(e) => setSciBridgeCode(e.target.value)}
              />

              <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                <button
                  className="btn btn-primary"
                  disabled={!bridge || sciBridgeBusy}
                  onClick={() => {
                    if (!bridge) return;
                    setSciBridgeBusy(true);
                    setSciBridgeError(null);
                    void runBridgeSciAudit(bridge, {
                      mode: sciBridgeMode,
                      c_code: sciBridgeCode,
                      spec: sciBridgeMode === 'check-spec' ? sciBridgeSpec : undefined,
                      ref_flags: sciBridgeMode === 'diff-c' ? sciBridgeRefFlags : undefined,
                      tgt_flags: sciBridgeMode === 'diff-c' ? sciBridgeTgtFlags : undefined,
                      cmp_mode: 'ieee_val',
                      n_fp_args: sciBridgeNArgs,
                      fp_width: sciBridgeRetType === 'f32' ? 32 : 64,
                      ret_type: sciBridgeRetType,
                      replay_bitwuzla: true,
                    })
                      .then((r) => {
                        setSciBridgeResult(r);
                        setSciBridgeBusy(false);
                      })
                      .catch((err) => {
                        setSciBridgeError(err instanceof Error ? err.message : String(err));
                        setSciBridgeBusy(false);
                      });
                  }}
                >
                  {sciBridgeBusy ? 'compiling & proving on m1…' : 'run live m1 sci-audit via bridge'}
                </button>
                {!bridge && (
                  <span style={{ fontSize: 11.5, color: 'var(--ink-muted)' }}>
                    Run <code>./anc bridge --port 8765</code> and click <code>m1 bridge [connect]</code> above.
                  </span>
                )}
              </div>

              {sciBridgeError && (
                <div style={{ fontSize: 12, color: 'var(--err, #ef4444)' }}>Bridge error: {sciBridgeError}</div>
              )}
              {sciBridgeResult && (
                <pre
                  style={{
                    margin: 0,
                    padding: 10,
                    borderRadius: 6,
                    border: '1px solid var(--border)',
                    background: 'var(--bg-elev)',
                    fontSize: 11,
                    maxHeight: 280,
                    overflow: 'auto',
                  }}
                >
                  {JSON.stringify(sciBridgeResult.result, null, 2)}
                </pre>
              )}
            </div>
          </div>
        </section>
      )}

      <footer className="footer">
        <span>finiteloop · arm64 formal verifier</span>
        <span>100% local · z3-wasm · bitwuzla-replayable .smt2 · SPEC_LIMITS.md</span>
      </footer>
    </div>
  );
}

function DisasmPane({
  title,
  hexValue,
  onHexChange,
  showHex,
  audit,
  parseError,
  secretBranchOffs,
  sizeDeltaPct,
}: {
  title: string;
  hexValue: string;
  onHexChange: (v: string) => void;
  showHex: boolean;
  audit: StaticAuditSummary | null;
  parseError: string | null;
  secretBranchOffs: Set<number>;
  sizeDeltaPct?: number;
}) {
  const statusTag = !audit
    ? ''
    : audit.tableLoads > 0
      ? `[! ${audit.tableLoads} s-box]`
      : secretBranchOffs.size > 0
        ? '[! secret-br]'
        : audit.hwCryptoOps > 0
          ? '[+ hw]'
          : audit.branches === 0
            ? 'ct-clean'
            : `${audit.branches} br`;

  return (
    <div className="pane">
      <div className="pane-head">
        <span className="pane-label">{title}</span>
        <span className="pane-stats">
          {audit ? `${audit.bytes}B · ${audit.insns}i` : ''}
          {sizeDeltaPct !== undefined && sizeDeltaPct < -0.5 ? ` (${sizeDeltaPct.toFixed(1)}%)` : ''}{' '}
          · {statusTag}
        </span>
      </div>

      {showHex && (
        <div className="hex-drawer">
          <div className="hex-caption">
            <span>raw u32 words (little-endian)</span>
            {parseError && <span>! {parseError}</span>}
          </div>
          <textarea
            className="hex-input"
            value={hexValue}
            onChange={(e) => onHexChange(e.target.value)}
            spellCheck={false}
            aria-label={`${title} ARM64 hex words`}
          />
        </div>
      )}

      <div className="disasm-scroll">
        {audit?.lines.map((line) => (
          <AsmLine
            key={line.offset}
            line={line}
            showHex={showHex}
            isFormalSecretBranch={secretBranchOffs.has(line.offset)}
          />
        ))}
      </div>
    </div>
  );
}

function AsmLine({
  line,
  showHex,
  isFormalSecretBranch,
}: {
  line: AuditedLine;
  showHex: boolean;
  isFormalSecretBranch: boolean;
}) {
  const isCritical = isFormalSecretBranch || line.severity === 'critical';
  const rowClass = [
    'asm-row',
    showHex ? 'with-hex' : '',
    isCritical ? 'critical' : line.severity === 'hw' ? 'hw' : '',
  ]
    .filter(Boolean)
    .join(' ');

  return (
    <div className={rowClass} title={line.tooltip}>
      <span className="asm-off">{line.offset.toString(16).padStart(3, '0')}</span>
      {showHex && <span className="asm-hex">{line.hex}</span>}
      <span className="asm-mnem">{line.mnemonic}</span>
      <span className="asm-ops">{line.operands}</span>
      <span className="asm-flag">{formatLineFlags(line, isFormalSecretBranch)}</span>
    </div>
  );
}

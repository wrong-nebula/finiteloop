/**
 * FiniteLoop Studio Phase 2 — Brain-vs-Hands Local Apple Silicon Bridge Client.
 *
 * Connects optionally to a local `./anc bridge` daemon on `http://127.0.0.1:8765`:
 *   - First-frame capability/version handshake (`GET /handshake`) with `catalog_sha256`
 *     and `max_frame_bytes` fencing.
 *   - SHA-256 integrity-verified `.o` binary frames (`POST /opt-obj`).
 *   - Live native Apple Silicon `MAP_JIT` + `dudect` Welch's `t`-test (`POST /dudect`).
 *   - Non-replaying `X-ANC-Request-ID` headers (`uncertain_do_not_replay` safety).
 */

export const DEFAULT_BRIDGE_URL = 'http://127.0.0.1:8765';
export const BRIDGE_PROTOCOL_VERSION = 'anc-bridge-v1';
export const BRIDGE_TOKEN_STORAGE_KEY = 'finiteloop.anc_bridge_token';

export function loadStoredBridgeToken(): string {
  try {
    return window.localStorage.getItem(BRIDGE_TOKEN_STORAGE_KEY) ?? '';
  } catch {
    return '';
  }
}

export function saveStoredBridgeToken(token: string): void {
  try {
    const trimmed = token.trim();
    if (trimmed) {
      window.localStorage.setItem(BRIDGE_TOKEN_STORAGE_KEY, trimmed);
    } else {
      window.localStorage.removeItem(BRIDGE_TOKEN_STORAGE_KEY);
    }
  } catch {
    // Ignore storage quota/private mode errors
  }
}

export interface BridgeHandshakeInfo {
  url: string;
  token: string;
  protocol_version: string;
  catalog_sha256: string;
  max_frame_bytes: number;
  chip_isa: string;
  methods: string[];
  mlx_ready: boolean;
  max_mlx_samples: number;
}

export interface BridgeDudectReceipt {
  verdict: string;
  certified: boolean;
  silicon: string;
  scope: string;
  welch_t: number | null;
  ct_silicon_pass: boolean | null;
  z3_proved: boolean | null;
  certificate_sha256: string;
  elapsed_ms: number;
  raw: Record<string, unknown>;
}

export interface BridgeOptObjResult {
  outputFilename: string;
  outputSha256: string;
  outputBytes: Uint8Array;
  manifestJson: string;
  patchedSymbols: number;
  savedBytes: number;
  scope: string;
}

export interface BridgeRelationalCTRepairResult {
  outputFilename: string;
  outputSha256: string;
  outputBytes: Uint8Array;
  diamondsPatched: number;
  strictCert: boolean;
  aliasMode: string;
  recheckVerdict: string;
  recheckVerified: boolean;
  elapsedMs: number;
  symbols: Array<{
    symbol: string;
    bytes: number;
    before_status: string;
    before_ct_proved: boolean;
    diamonds_patched: number;
    after_status: string;
    after_ct_proved: boolean;
  }>;
}

function makeRequestId(prefix: string): string {
  const rand = Math.random().toString(16).slice(2, 10);
  return `${prefix}-${Date.now().toString(36)}-${rand}`;
}

async function sha256Hex(bytes: Uint8Array): Promise<string> {
  const buf = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
  const digest = await crypto.subtle.digest('SHA-256', buf);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('');
}

function bytesToBase64(bytes: Uint8Array): string {
  let bin = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    bin += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(bin);
}

function base64ToBytes(b64: string): Uint8Array {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

export async function connectLocalBridge(
  token: string,
  url = DEFAULT_BRIDGE_URL,
): Promise<BridgeHandshakeInfo> {
  const cleanToken = token.trim();
  if (!cleanToken) {
    throw new Error('Bridge session token required (copy from `./anc bridge` terminal output).');
  }
  const ctrl = new AbortController();
  const timer = window.setTimeout(() => ctrl.abort(), 2500);
  try {
    const res = await fetch(`${url.replace(/\/$/, '')}/handshake`, {
      method: 'GET',
      headers: {
        'X-ANC-Token': cleanToken,
      },
      signal: ctrl.signal,
    });
    if (res.status === 401) {
      throw new Error('Bridge rejected session token (401 Unauthorized).');
    }
    if (!res.ok) throw new Error(`Bridge handshake HTTP ${res.status}`);
    const data = await res.json();
    if (!data.ok || data.protocol_version !== BRIDGE_PROTOCOL_VERSION) {
      throw new Error(`Incompatible bridge protocol: ${data.protocol_version ?? 'unknown'}`);
    }
    return {
      url: url.replace(/\/$/, ''),
      token: cleanToken,
      protocol_version: String(data.protocol_version),
      catalog_sha256: String(data.catalog_sha256),
      max_frame_bytes: Number(data.max_frame_bytes),
      chip_isa: String(data.chip_isa ?? 'apple-silicon'),
      methods: Array.isArray(data.methods) ? data.methods : [],
      mlx_ready: Boolean(data.mlx_ready),
      max_mlx_samples: Number(data.max_mlx_samples ?? 4),
    };
  } finally {
    window.clearTimeout(timer);
  }
}

export async function runBridgeDudect(
  bridge: BridgeHandshakeInfo,
  opts: {
    candidateWordsHex: string;
    baselineWordsHex?: string;
    abi: 'scalar' | 'neon' | 'mem64';
    inRw: boolean;
    secretX2: boolean;
    name: string;
  },
): Promise<BridgeDudectReceipt> {
  const reqId = makeRequestId('dudect');
  const res = await fetch(`${bridge.url}/dudect`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'X-ANC-Token': bridge.token,
      'X-ANC-Protocol': bridge.protocol_version,
      'X-ANC-Catalog-SHA256': bridge.catalog_sha256,
      'X-ANC-Request-ID': reqId,
    },
    body: JSON.stringify({
      candidate_u32_words: opts.candidateWordsHex,
      baseline_u32_words: opts.baselineWordsHex ?? null,
      abi: opts.abi,
      in_rw: opts.inRw,
      secret_x2: opts.secretX2,
      name: opts.name,
      dudect_rounds: 240,
    }),
  });
  const data = await res.json();
  if (!res.ok || !data.ok || !data.certificate) {
    throw new Error(data.error ?? `Bridge dudect failed (${res.status})`);
  }
  const cert = data.certificate as Record<string, any>;
  const layer2 = cert.layers?.layer2_silicon_dudect ?? {};
  const layer3 = cert.layers?.layer3_z3_equiv ?? {};
  return {
    verdict: String(cert.verdict ?? 'UNKNOWN'),
    certified: Boolean(cert.certified),
    silicon: String(cert.silicon ?? bridge.chip_isa),
    scope: String(cert.attestation?.scope ?? 'apple-silicon-map-jit-dudect-z3'),
    welch_t: typeof layer2.welch_t === 'number' ? layer2.welch_t : null,
    ct_silicon_pass: typeof layer2.ct_silicon_pass === 'boolean' ? layer2.ct_silicon_pass : null,
    z3_proved: typeof layer3.proved_equiv === 'boolean' ? layer3.proved_equiv : null,
    certificate_sha256: String(cert.certificate_sha256 ?? ''),
    elapsed_ms: Number(cert.elapsed_ms ?? 0),
    raw: cert,
  };
}

export async function runBridgeOptMachO(
  bridge: BridgeHandshakeInfo,
  filename: string,
  rawBytes: Uint8Array,
  runDudect = true,
): Promise<BridgeOptObjResult> {
  if (rawBytes.length > bridge.max_frame_bytes) {
    throw new Error(`Object (${rawBytes.length}B) exceeds bridge frame cap (${bridge.max_frame_bytes}B)`);
  }
  const declaredSha = await sha256Hex(rawBytes);
  const reqId = makeRequestId('optobj');
  const res = await fetch(`${bridge.url}/opt-obj`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'X-ANC-Token': bridge.token,
      'X-ANC-Protocol': bridge.protocol_version,
      'X-ANC-Catalog-SHA256': bridge.catalog_sha256,
      'X-ANC-Request-ID': reqId,
    },
    body: JSON.stringify({
      filename,
      declared_sha256: declaredSha,
      payload_b64: bytesToBase64(rawBytes),
      run_dudect: runDudect,
    }),
  });
  const data = await res.json();
  if (!res.ok || !data.ok) {
    throw new Error(data.error ?? `Bridge opt-obj failed (${res.status})`);
  }
  const outBytes = base64ToBytes(String(data.output_b64));
  const actualSha = await sha256Hex(outBytes);
  if (actualSha !== String(data.output_sha256)) {
    throw new Error('Bridge returned corrupted .opt.o (SHA-256 mismatch)');
  }
  const manifest = data.manifest ?? {};
  return {
    outputFilename: String(data.output_filename ?? `${filename}.opt.o`),
    outputSha256: actualSha,
    outputBytes: outBytes,
    manifestJson: JSON.stringify(manifest, null, 2),
    patchedSymbols: Number(manifest.summary?.patched_symbols ?? 0),
    savedBytes: Number(manifest.summary?.active_code_bytes_saved ?? 0),
    scope: String(manifest.attestation?.scope ?? 'apple-silicon-map-jit-dudect-z3'),
  };
}

export async function runBridgeRelationalCTRepair(
  bridge: BridgeHandshakeInfo,
  filename: string,
  rawBytes: Uint8Array,
  opts?: { symbol?: string; policyPreset?: string; aliasMode?: string; strictCert?: boolean },
): Promise<BridgeRelationalCTRepairResult> {
  if (rawBytes.length > bridge.max_frame_bytes) {
    throw new Error(`Object (${rawBytes.length}B) exceeds bridge frame cap (${bridge.max_frame_bytes}B)`);
  }
  const declaredSha = await sha256Hex(rawBytes);
  const reqId = makeRequestId('relct');
  const res = await fetch(`${bridge.url}/relational-ct-repair`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'X-ANC-Token': bridge.token,
      'X-ANC-Protocol': bridge.protocol_version,
      'X-ANC-Catalog-SHA256': bridge.catalog_sha256,
      'X-ANC-Request-ID': reqId,
    },
    body: JSON.stringify({
      filename,
      declared_sha256: declaredSha,
      payload_b64: bytesToBase64(rawBytes),
      symbol: opts?.symbol ?? null,
      policy_preset: opts?.policyPreset ?? 'abi_secret_all_args',
      alias_mode: opts?.aliasMode ?? 'same_or_disjoint',
      strict_cert: opts?.strictCert ?? true,
    }),
  });
  const data = await res.json();
  if (!res.ok || !data.ok) {
    throw new Error(data.error ?? `Bridge relational-ct-repair failed (${res.status})`);
  }
  const outBytes = base64ToBytes(String(data.output_b64));
  const actualSha = await sha256Hex(outBytes);
  if (actualSha !== String(data.output_sha256)) {
    throw new Error('Bridge returned corrupted .ct.o (SHA-256 mismatch)');
  }
  return {
    outputFilename: String(data.output_filename ?? `${filename}.ct.o`),
    outputSha256: actualSha,
    outputBytes: outBytes,
    diamondsPatched: Number(data.diamonds_patched ?? 0),
    strictCert: Boolean(data.strict_cert),
    aliasMode: String(data.alias_mode ?? 'same_or_disjoint'),
    recheckVerdict: String(data.recheck_verdict ?? 'UNKNOWN'),
    recheckVerified: Boolean(data.recheck_verified),
    elapsedMs: Number(data.elapsed_ms ?? 0),
    symbols: Array.isArray(data.symbols) ? data.symbols : [],
  };
}

export interface BridgeSciAuditResult {
  elapsedMs: number;
  result: Record<string, any>;
}

export async function runBridgeSciAudit(
  bridge: BridgeHandshakeInfo,
  opts: {
    mode: 'check-spec' | 'diff-c';
    c_code: string;
    spec?: string;
    flags?: string;
    ref_flags?: string;
    tgt_flags?: string;
    cmp_mode?: string;
    n_fp_args?: number;
    fp_width?: 32 | 64;
    ret_type?: string;
    bound?: number;
    finite_only?: boolean;
    replay_bitwuzla?: boolean;
  },
): Promise<BridgeSciAuditResult> {
  const reqId = makeRequestId('sci');
  const res = await fetch(`${bridge.url}/sci-audit`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'X-ANC-Token': bridge.token,
      'X-ANC-Protocol': bridge.protocol_version,
      'X-ANC-Catalog-SHA256': bridge.catalog_sha256,
      'X-ANC-Request-ID': reqId,
    },
    body: JSON.stringify(opts),
  });
  const data = await res.json();
  if (!res.ok || !data.ok) {
    throw new Error(data.error ?? `Bridge sci-audit failed (${res.status})`);
  }
  return {
    elapsedMs: Number(data.elapsed_ms ?? 0),
    result: (data.result ?? {}) as Record<string, any>,
  };
}

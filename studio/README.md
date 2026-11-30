# FiniteLoop Studio

100% client-side, zero-backend Apple Silicon ARM64 formal equivalence prover and Mach-O `.o` constant-time auditor powered by **Z3 WebAssembly (`z3-solver` 4.16)**.

> *A pun on 1 Infinite Loop — proving bounded, finite-path, constant-time ARM64 execution.*

## Features
- **Live Z3-Wasm ARM64 SMT Prover (`[1] prover`):** Proves bit-exact functional equivalence across `2^384` (scalar), `2^512` (128-bit NEON & 64-byte buffers), and `2^640` (`in_rw` + `x2` swap kernels), catches secret-dependent branches with concrete witness values, and synthesizes `SAT` counterexamples on 1-bit bugs.
- **Mach-O `.o` Inspector & In-Browser Auto-Patcher (`[2] mach-o .o`):** Drop any local Apple Silicon `.o` file (or load bundled `tinyaes_O2.o`, `tweetnacl_O2.o`, `monocypher_O2.o`) to audit `__TEXT,__text` symbols, run **Z3-Wasm verified in-place patching**, and download a linkable `.opt.o` + SHA-256 `proof.json` manifest directly from your browser.

## Run Locally
```bash
npm install
npm run dev
```

## Static Deployment (Zero Backend)
`npm run build` outputs a self-contained static bundle in `dist/`:
- **Cloudflare Pages / Netlify:** `public/_headers` automatically configures `COOP`/`COEP` headers for Z3-Wasm `SharedArrayBuffer`.
- **Vercel:** `vercel.json` sets the required `COOP`/`COEP` headers automatically.
- **GitHub Pages / generic HTTPS static hosts:** `public/coi-serviceworker.js` + `base: './'` enables cross-origin isolation automatically on first load with zero server configuration.

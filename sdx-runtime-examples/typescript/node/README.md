# Node.js SDX examples moved

The Node.js conformance examples and the canonical TypeScript bindings now live in the main deeplearning4j repository:

- `nd4j/sdx-runtime-examples/typescript/node` — opt-in examples
- `libnd4j/include/dsp/runtime/bindings/typescript` — SDK-owned binding sources

They are not built by default. See the main repository's `nd4j/sdx-runtime-examples/README.md` and enable the SDX reactor with `-Psdx` when needed.

Local `dist/` and `node_modules/` directories are generated output and are intentionally not migration inputs.

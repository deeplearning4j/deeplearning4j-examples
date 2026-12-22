# SDX runtime examples

The full conformance and lifecycle examples moved into the main
`deeplearning4j` repository at:

`nd4j/sdx-runtime-examples`

Activate that module explicitly with Maven profile `sdx`. This examples repository keeps
the small `BasicUsage` quickstarts under the language directories and the browser WebAssembly
(`typescript/wasm`) demonstration, which are not part of the Maven lifecycle. Node.js and
React Native conformance examples moved to `nd4j/sdx-runtime-examples/typescript/`.

The deterministic `models/mlp.sdz` fixture and its contract now live in the
`sdx-runtime-examples-fixture` JAR. Legacy end-to-end directories below contain
pointers only.

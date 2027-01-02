# GraalVM Native Image + ND4J Example

This module shows how to compile a SameDiff/ND4J Java application into a standalone
native executable using GraalVM native-image. The resulting binary has no JVM dependency
and starts in milliseconds.

## What is GraalVM native-image?

[GraalVM native-image](https://www.graalvm.org/native-image/) performs ahead-of-time (AOT)
compilation of Java bytecode into a platform-specific executable. The build process performs
closed-world analysis: it traces all reachable code at build time and compiles only that code,
with no JIT and no class-loading at runtime.

## Why ND4J Requires Special Configuration

ND4J poses two major challenges for native-image:

**1. JNI (JavaCPP native bindings):**
ND4J delegates all computation to a C++ library (`libnd4jcpu.so` on Linux). JavaCPP loads
this library at runtime via `System.loadLibrary` and uses JNI to call into it. Native-image
must be told which JNI methods exist (`-H:+JNI`, `jni-config.json`) and must bundle the
`.so` files into the executable (`-H:IncludeResources`).

**2. Reflection (op registry, SameDiff, ServiceLoader):**
ND4J discovers its CPU backend via `ServiceLoader` and instantiates hundreds of op classes
via reflection at runtime. Native-image performs closed-world analysis that cannot see
dynamic reflection calls unless they are registered in `reflect-config.json`.

Additionally, several classes capture state (classloaders, environment pointers) in their
static initializers that must NOT be executed at build time. These are deferred to runtime
via `--initialize-at-run-time`.

## Framework Native-Image Support (ADR 0099)

The framework ships `META-INF/native-image/` configuration in each relevant module.
These files are automatically picked up by native-image when the jars are on the classpath:

| Module | File | Key content |
|---|---|---|
| `nd4j-api` | `native-image.properties` | `--initialize-at-run-time` for `Nd4j`, `NativeOpsHolder`, `DifferentialFunctionClassHolder`, all JavaCPP `Raw` indexers |
| `nd4j-api` | `reflect-config.json` | Full SameDiff op hierarchy, `DifferentialFunction`, all SD namespaces |
| `nd4j-common` | `native-image.properties` | `--initialize-at-run-time=org.nd4j.common.config.ND4JClassLoading` |
| `nd4j-native` | `native-image.properties` | `--initialize-at-run-time` for `Nd4jCpu`, `Loader`, `Pointer`, `NativeOpExecutioner`; `-H:+JNI`; `IncludeResources` for all platform `.so` |
| `nd4j-native` | `reflect-config.json` | CPU backend classes: `NDArray`, `CpuMemoryManager`, etc. |
| `nd4j-native` | `jni-config.json` | `NativeOps` / `NativeOpsHolder` JNI declarations |

## Prerequisites

1. **GraalVM JDK 17+** with `native-image` installed:

   ```bash
   # via sdkman (recommended)
   sdk install java 21.0.10-graal
   sdk use java 21.0.10-graal
   # native-image is bundled with Oracle GraalVM; for Community Edition:
   # gu install native-image

   # Verify:
   native-image --version
   ```

2. **ND4J `1.0.0-rewrite-alpha2` jars** (resolved automatically from Maven Central, or installed locally in `~/.m2`):

   ```bash
   ls ~/.m2/repository/org/eclipse/deeplearning4j/nd4j-native/1.0.0-rewrite-alpha2/
   ```

   If the jars are missing, build the framework first:
   ```bash
   # From the deeplearning4j repo:
   mvn -Pnative,cpu -Dlibnd4j.triton=ON \
     -Dlibnd4j.buildthreads=12 \
     -pl libnd4j,:nd4j-native-preset,:nd4j-cpu-backend-common,:nd4j-native \
     install -DskipTests 2>&1 | tee cpu-build-output.log
   ```

## JVM Test (no native-image required)

Verify the example runs on the JVM first:

```bash
cd graalvm-native-image-example
mvn -nsu compile exec:java
```

Expected output:
```
=== ND4J GraalVM Native Image Example ===

--- Section 1: Eager ND4J Operations ---
Input [3x4]:
...
ReLU:
...
Softmax (row-wise):
...
Sum of all elements: ...
Mean of all elements: ...
Argmax per row (axis=1): ...

--- Section 2: SameDiff 2-Layer MLP ---
Architecture: input(4) -> dense(8, relu) -> dense(2, softmax)
...
Row sums (should all be ~1.0): ...

Example completed successfully.
```

## Native Build

### Option 1: Using the helper script

```bash
# Make sure GraalVM's native-image is on your PATH first:
export JAVA_HOME="$HOME/.sdkman/candidates/java/21.0.10-graal"
export PATH="$JAVA_HOME/bin:$PATH"

cd graalvm-native-image-example
./build-native.sh
```

### Option 2: Direct Maven

```bash
cd graalvm-native-image-example
mvn -nsu -Pnative package
```

The build takes 5–15 minutes. A successful build produces:

```
target/nd4j-native-inference   (Linux/macOS)
```

## Run the Native Binary

```bash
./target/nd4j-native-inference
```

The binary starts in milliseconds (no JVM warmup) and produces the same output as the
JVM run above.

## Understanding the --initialize-at-run-time Classes

These classes must NOT be initialized at image build time:

| Class | Reason |
|---|---|
| `org.nd4j.linalg.factory.Nd4j` | Uses `ServiceLoader` to discover the backend at runtime; build-time classloader would bake the wrong backend |
| `org.nd4j.nativeblas.NativeOpsHolder` | Loads the JNI library (`libnd4jcpu.so`) at first access; must happen at runtime after extraction |
| `org.nd4j.common.config.ND4JClassLoading` | Captures the context classloader in its static initializer; build-time init bakes the image builder's classloader |
| `org.nd4j.imports.converters.DifferentialFunctionClassHolder` | Scans op classes reflectively; reflection is only safe after runtime init |
| `org.nd4j.linalg.cpu.nativecpu.bindings.Nd4jCpu` | Generated JNI binding; loads `libnd4jcpu.so` |
| `org.bytedeco.javacpp.Loader` | Extracts and loads native libraries from classpath resources at runtime |
| `org.bytedeco.javacpp.Pointer` | Wraps native pointers; depends on `Loader` having run |
| `org.nd4j.linalg.cpu.nativecpu.ops.NativeOpExecutioner` | Connects to loaded native library |
| `org.bytedeco.javacpp.indexer.Raw` (and all `*RawIndexer` subclasses) | Use `Unsafe` for zero-copy memory access; `Unsafe` is not available at build time |

## Troubleshooting

**`ERROR: native-image not found on PATH`**
Install GraalVM and add it to PATH. See Prerequisites above.

**`Could not find artifact org.eclipse.deeplearning4j:nd4j-native:jar:1.0.0-rewrite-alpha2`**
Ensure Maven can reach Maven Central (remove `-nsu` / `-o` if dependencies have not yet been cached in `~/.m2`), or build the framework locally first.

**`UnsatisfiedLinkError` at runtime**
The `.so` file was not bundled. Check that `-H:IncludeResources=.*\.so$` is in the buildArgs.
Also ensure the native classifier jar (`nd4j-native-...-linux-x86_64.jar`) is on the classpath.

**`ClassInitializationError` at build time**
A class that performs JNI or `ServiceLoader` operations is being initialized at build time.
Add `--initialize-at-run-time=<classname>` to the buildArgs in pom.xml.

**Long build time**
Native image analysis of ND4J's large class hierarchy takes 5–15 minutes. This is expected.
The resulting binary is worth the wait for deployment scenarios.

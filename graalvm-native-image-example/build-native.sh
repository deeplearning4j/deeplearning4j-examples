#!/usr/bin/env bash
#
# Licensed to the Apache Software Foundation (ASF) under one or more
# contributor license agreements.  See the NOTICE file distributed with
# this work for additional information regarding copyright ownership.
# The ASF licenses this file to You under the Apache License, Version 2.0
# (the "License"); you may not use this file except in compliance with
# the License.  You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# build-native.sh — compile the ND4J native-image example into a standalone binary.
#
# Prerequisites:
#   - GraalVM JDK 17+ with native-image tool installed
#     (sdkman: sdk install java 21.0.10-graal; gu install native-image)
#   - ND4J 1.0.0-rewrite-alpha2 jars (resolved from Maven Central or local ~/.m2)
#
# Usage:
#   ./build-native.sh [extra mvn args]
#
# Output:
#   target/nd4j-native-inference   (Linux/macOS)
#   target/nd4j-native-inference.exe  (Windows)

set -euo pipefail

# Check for native-image
if ! command -v native-image &>/dev/null; then
    echo "ERROR: native-image not found on PATH."
    echo ""
    echo "Options:"
    echo "  1. Install GraalVM via sdkman:"
    echo "       sdk install java 21.0.10-graal"
    echo "       sdk use java 21.0.10-graal"
    echo "       gu install native-image"
    echo ""
    echo "  2. Or set JAVA_HOME to a GraalVM installation that has native-image:"
    echo "       export JAVA_HOME=\"\$HOME/.sdkman/candidates/java/21.0.10-graal\""
    echo "       export PATH=\"\$JAVA_HOME/bin:\$PATH\""
    echo ""
    echo "  3. Or use the sdkman GraalVM directly:"
    echo "       JAVA_HOME=\"\$HOME/.sdkman/candidates/java/21.0.10-graal\" \\"
    echo "       PATH=\"\$JAVA_HOME/bin:\$PATH\" \\"
    echo "       ./build-native.sh"
    exit 1
fi

echo "Found: $(native-image --version)"
echo "Building native image (this may take 5-15 minutes)..."
echo ""

exec mvn -nsu -Pnative package "$@"

#
#  ******************************************************************************
#  *
#  * This program and the accompanying materials are made available under the
#  * terms of the Apache License, Version 2.0 which is available at
#  * https://www.apache.org/licenses/LICENSE-2.0.
#  *
#  *  See the NOTICE file distributed with this work for additional
#  *  information regarding copyright ownership.
#  * Unless required by applicable law or agreed to in writing, software
#  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
#  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
#  * License for the specific language governing permissions and limitations
#  * under the License.
#  *
#  * SPDX-License-Identifier: Apache-2.0
#  *****************************************************************************
#
"""Minimal SDX Runtime usage example."""

import sys
import numpy as np
from sdx_runtime import SdxRuntime

model_path = sys.argv[1] if len(sys.argv) > 1 else "path/to/model.sdz"

# Create runtime (auto-detects library from SDK layout)
runtime = SdxRuntime()
print(f"ABI version: {runtime.abi_version()}")

# Load a compiled model bundle
model = runtime.load_model(model_path)

# Create execution context
ctx = model.create_context()

# Prepare input as a numpy array
input_data = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)

# Run inference
outputs = ctx.run([input_data])
print(f"Output shape: {outputs[0].shape}")
print(f"Output values: {outputs[0]}")

# Cleanup
ctx.close()
model.close()
runtime.close()

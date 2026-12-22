/*
 *  ******************************************************************************
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  *  See the NOTICE file distributed with this work for additional
 *  *  information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

use sdx_runtime::{runtime_abi_version, Runtime};

fn main() {
    let model_path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "path/to/model.sdz".to_string());

    println!("ABI version: {}", runtime_abi_version());

    let runtime = Runtime::create(None).expect("Failed to create runtime");
    let _model = runtime
        .load_model(&model_path, None)
        .expect("Failed to load model");

    println!("Runtime created successfully.");
}

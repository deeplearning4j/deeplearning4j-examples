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

import org.nd4j.dsp.runtime.SdxRuntime;

public class BasicUsage {
    public static void main(String[] args) {
        String modelPath = args.length > 0 ? args[0] : "path/to/model.sdz";
        try (SdxRuntime runtime = SdxRuntime.create()) {
            System.out.println("ABI version: " + runtime.abiVersion());

            try (SdxRuntime.SdxModel model = runtime.loadModel(modelPath, null)) {
                try (SdxRuntime.SdxContext ctx = model.createContext(null)) {
                    System.out.println("Runtime created successfully.");
                }
            }
        }
    }
}

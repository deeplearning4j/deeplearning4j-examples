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

using System;
using Nd4j.Dsp.Runtime;

class BasicUsage
{
    static void Main(string[] args)
    {
        var modelPath = args.Length > 0 ? args[0] : "path/to/model.sdz";
        using var runtime = SdxRuntime.Create();
        Console.WriteLine($"ABI version: {runtime.AbiVersion()}");

        using var model = runtime.LoadModel(modelPath);
        using var ctx = model.CreateContext();

        Console.WriteLine("Runtime created successfully.");
    }
}

# Third-party notices

This project is released under the BSD 3-Clause License (see `LICENSE`). It includes the
following third-party code and data.

## Infinigen

`src/adv_proc/environments/indoor/_gen/vendor/chair_params.py` is vendored from Infinigen
(https://github.com/princeton-vl/infinigen, `src/infinigen2` at 3f58bb8, `objects/chair.py`).

```
BSD 3-Clause License

Copyright (c) 2023, Princeton University

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## procfunc

`src/adv_proc/environments/indoor/_gen/vendor/fast_procfunc.py` is an extract of procfunc 0.35
(https://github.com/princeton-vl/procfunc).

```
Copyright 2026 Princeton University

Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote products derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## MakeHuman garments (CC0)

`src/adv_proc/environments/indoor/_gen/human/assets/garments/toigo_fisherman_sweater.npz` and
`toigo_wool_pants.npz` are compiled from "Fisherman Sweater"
(http://www.makehumancommunity.org/node/1187) and "Wool Pants"
(http://www.makehumancommunity.org/node/1194) by MargaretToigo, released under CC0 1.0
(https://creativecommons.org/publicdomain/zero/1.0/).

## CMU Graphics Lab Motion Capture Database

`src/adv_proc/environments/indoor/_gen/human/assets/cmu_pose_prior_aa_global.npz` is fit to
motion capture data. The data used in this project was obtained from mocap.cs.cmu.edu. The
database was created with funding from NSF EIA-0196217.

## Dependencies

Dependencies are installed separately and are not distributed with this project. The body model
is anny (Apache-2.0, https://github.com/naver/anny) with MakeHuman/MPFB2 assets (CC0).
nvdiffrast (https://github.com/NVlabs/nvdiffrast) is licensed under the NVIDIA Source Code
License, which permits non-commercial use only.

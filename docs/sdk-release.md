# SDK、兼容性与发布 / SDK, compatibility and releases

phono-core 独立维护版本，唯一来源是根目录 `VERSION.txt`。Release 标签必须为对应的 `vX.Y.Z`，前端通过普通提交更新 SDK 版本，不要求同步前端版本，也不触发跨仓库发布。

phono-core owns its version, with the root `VERSION.txt` as the single source. Release tags must match `vX.Y.Z`. Frontends update their SDK dependency in ordinary commits; their versions are independent and no cross-repository release is triggered.

## 使用 SDK / Consume the SDK

从 [GitHub Releases](https://github.com/phono-project/phono-core/releases) 下载对应版本的平台 SDK，解压到任意 SDK 前缀。正式发布覆盖以下五个平台，模型不随 SDK 打包。

Download the platform SDK for the desired version from [GitHub Releases](https://github.com/phono-project/phono-core/releases) and extract into an SDK prefix. Releases cover the following five platforms. Models are distributed separately.

| 平台 / Platform | Release 资产 / Release asset |
| --- | --- |
| Linux x86_64 | `phono-core-sdk-X.Y.Z-linux-x86_64.tar.gz` |
| Linux ARM64 | `phono-core-sdk-X.Y.Z-linux-arm64.tar.gz` |
| Windows x64 | `phono-core-sdk-X.Y.Z-windows-x64.zip` |
| macOS ARM64 | `phono-core-sdk-X.Y.Z-macos-arm64.tar.gz` |
| Android ARM64 | `phono-core-sdk-X.Y.Z-android-armv8.tar.gz` |

SDK 包含 `include/phono-core/phono_api.h`、Linux 的 `lib/libphono_core.so` 或 Windows 的 `bin/phono_core.dll` 和 `lib/phono_core.lib`、`lib/cmake/phono-core`、`share/licenses/phono-core`、`share/phono-core/VERSION` 及 Linux / macOS 的 `build-info.json`。安装后的 C API 可以由纯 C 工程链接，不要求消费者安装 ExecuTorch、Python 或 core 源码。

The SDK contains `include/phono-core/phono_api.h`, Linux `lib/libphono_core.so` or Windows `bin/phono_core.dll` and `lib/phono_core.lib`, `lib/cmake/phono-core`, `share/licenses/phono-core`, `share/phono-core/VERSION`, and Linux / macOS `build-info.json`. A C-only project can link the installed C API without installing ExecuTorch, Python, or core sources.

```cmake
find_package(phono-core 0.1.3 CONFIG REQUIRED)
target_link_libraries(frontend PRIVATE phono::core)
```

配置消费者时通过 `-DCMAKE_PREFIX_PATH=<SDK-prefix>` 指定 SDK。Windows 安装时将 DLL 放在应用目录，Linux 前端按自己的发行版和安装布局部署共享库。

Configure consumers with `-DCMAKE_PREFIX_PATH=<SDK-prefix>`. On Windows, deploy the DLL alongside the application. Linux frontends deploy the shared library according to their distribution and installation layout.

## 兼容范围 / Compatibility

公开接口是 `phono_api.h` 中的 C ABI，构建信息记录其 ABI 代数为 1。对象通过不透明句柄传递；字符串、数组和候选结果须用对应的 `phono_free` 或结果释放函数释放。配置 JSON 的版本与模型格式版本分别校验，C++ 内部类不属于 SDK 接口。修改现有导出函数、枚举值或公开结构布局属于 ABI 变更，应更新版本并重新验证前端。

The public interface is the C ABI in `phono_api.h`; build information records ABI generation 1. Objects use opaque handles, and returned strings, arrays, and candidate results must be released with the matching `phono_free` or result-release function. Configuration JSON versions and model format versions are checked separately. Internal C++ classes are outside the SDK interface. Changing existing exports, enum values, or public structure layouts changes the ABI and requires a version update and frontend verification.

0.2.x 只接受模型 3.0 和词典 1.0。CI 通过 PHONO_MODEL_URL 和 PHONO_MODEL_SHA256 固定单个模型 ZIP，发布必须通过真实模型测试。ExecuTorch 提交由 justfile 锁定，SQLite 和 PicoSHA2 由 cmake/resources.cmake 锁定，禁用 SQLite 扩展加载。算子表取 RVQ96 和分割器的并集。

Core 0.2.x requires model 3.0 and dictionary 1.0. Release CI requires PHONO_MODEL_URL and PHONO_MODEL_SHA256 for the model ZIP. The justfile pins ExecuTorch and cmake/resources.cmake pins SQLite and PicoSHA2. SQLite extensions are disabled.

Windows x64 使用静态 MSVC CRT。macOS ARM64 使用 Xcode Apple Clang、系统 libc++ 和 macOS 14.0 部署目标，不要求用户安装 Conda 运行库；Android ARM64 使用 NDK 交叉编译，目标为 API 26、`arm64-v8a` 和 `c++_shared`。Linux x86_64 与 ARM64 分别使用对应的 Pixi 构建环境。

Windows x64 uses the static MSVC CRT. macOS ARM64 uses Xcode Apple Clang, system libc++, and a macOS 14.0 deployment target, with no Conda runtime required. Android ARM64 is cross-compiled with the NDK for API 26, `arm64-v8a`, and `c++_shared`. Linux x86_64 and ARM64 use their respective Pixi build environments.

## 模型包布局 / Model package layout

模型根目录包含 manifest.json、vocabs/ 和 bins/。核心校验资源摘要与格式。安装器必须事先验证可信来源及 ZIP 摘要。SQLite 快照在加载时建立全热索引，不要在前端主线程加载。模型包包含原有分割器，双拼关闭 tokenizer.use_segmenter。字音对按 UTF-8 词面和单空格分隔的完整拼音传入。用户编辑和持久化由前端控制。配置中的 dictionaries 是已解包的词典目录列表，默认空。未编码行不进入模型，编码不匹配会跳过对应词库并报告诊断。

Use extracted roots. Verify archive provenance and SHA-256 before installation. The model root contains manifest.json, vocabs/ and bins/. Load immutable SQLite snapshots on a worker. The engine checks member digests, expands dictionary indexes in RAM and skips incompatible codes with a diagnostic. Set tokenizer.use_segmenter to false for explicit syllables.

```json
{"schema_version":"1.0","dictionaries":["/absolute/base","/absolute/third-party"]}
```

| Role | Format |
|---|---|
| bins/pre_model.pte | W8A8 fill and step, beam 3, causal layers 0/2/3 |
| bins/post_model.pte | W8A8 forward, two pinyin KV outputs for layers 0/2 |
| bins/pinyin_segment.pte | F32 BHWC scorer, 3–512 keys |
| bins/term_encoder.pte | F32 [1–8,1024] to [1–8,128], before RoPE |
| bins/embeddings | shared F32 text and pinyin rows |
| bins/lm_head | symmetric int8 rows, F32 scales, little-bit-order candidate bitmap |
| bins/rvq | F32 joint [12,64,128] and v_refine [4,64,64] |
| dictionary.sqlite3 | entry(id,surface,reading,codes), 16 little-bit-order 6-bit indices per token |

Use phono_encoder_create for offline conversion or phono_encoder_from_engine to share immutable tables. Each encoder owns its execution state. Serialize calls per handle. The first 12 stages reconstruct KV and the last four refine V. Boundary B indexes the visible suffix of the full word. Never re-encode a suffix in isolation.

### 候选合并 / Candidate policy

phono_candidates_rank accepts policy 1.0 JSON. Pass only enabled sources. The array defines tie priority. Supply hits in deterministic source order. Use an effect key that includes consumption and remaining composition. The module groups equal text and effect, adds each source weight once, compares minimum rank per source in priority order, then preserves first occurrence. Every evidence record retains its own action. The caller decides which actions are deletable.

```json
{"policy_version":"1.0","sources":[
  {"id":"user","weight":30,"hits":[{"text":"北京","effect":"all","rank":0,"action":"record-7"}]},
  {"id":"model","weight":100,"hits":[{"text":"北京","effect":"all","rank":1,"action":"beam-1"}]},
  {"id":"english","weight":10,"hits":[]},
  {"id":"native","weight":0,"hits":[]}
]}
```

## 构建与验证 / Build and verify

所有平台使用同一个 Pixi 入口和对应的原生 CMake preset。Linux x86_64 / ARM64 锁定 GCC 13.3.0 与 glibc 2.28 sysroot；macOS 使用所选 Xcode 的工具链，Windows 使用 MSVC。Linux 配置脚本检查工具链版本，清理 Conda 的 `LDFLAGS`，并以构建目录中的独立 GCC specs 去除工具链隐式 RPATH，不修改已安装的编译器。

All platforms use the same Pixi entry points and their native CMake presets. Linux x86_64 / ARM64 pin GCC 13.3.0 and a glibc 2.28 sysroot; macOS uses the selected Xcode toolchain and Windows uses MSVC. Linux configuration checks the toolchain version, cleans Conda's `LDFLAGS`, and uses a separate GCC specs file in the build directory to suppress implicit toolchain RPATHs without modifying the installed compiler.

```sh
pixi install --locked
pixi run --locked setup
pixi run --locked config
pixi run --locked build
pixi run --locked test
pixi run --locked install
pixi run --locked python tools/package_sdk.py
```

模型可用时，将 `PHONO_TEST_MODEL_DIR` 设为模型包绝对路径后运行同一个 `pixi run --locked test`。Linux 打包前检查实际安装共享库：只导出 C ABI、无 RPATH / RUNPATH，GLIBC ≤ 2.28、GLIBCXX ≤ 3.4.32、CXXABI ≤ 1.3.14。检查失败即停止打包；结果和编译器版本写入 SDK 的 `share/phono-core/build-info.json`。

With a model available, set `PHONO_TEST_MODEL_DIR` to its absolute package path and run the same `pixi run --locked test`. Before Linux packaging, the installed shared library must export only the C ABI, contain no RPATH / RUNPATH, and require GLIBC ≤ 2.28, GLIBCXX ≤ 3.4.32 and CXXABI ≤ 1.3.14. A failed check stops packaging; the report and compiler version are recorded in the SDK's `share/phono-core/build-info.json`.

macOS 配置通过 `xcrun` 显式选择 Apple Clang、SDK 和归档工具，清空 Conda 的编译、头文件与库搜索参数。仅删除 `LDFLAGS` 中的 RPATH 不足以隔离 Conda Clang 的默认配置。dylib 的安装名固定为 `@rpath/libphono_core.dylib`；消费者自行提供运行库搜索路径，core 不嵌入 RPATH。打包前检查 ARM64 架构、部署目标、仅 C ABI 导出和系统库依赖，并移动 SDK 后以纯 C CMake 消费者实际链接、运行；此检查不使用 `DYLD_*` 覆盖。报告写入 `build-info.json`，失败停止发布。

macOS configuration uses `xcrun` to explicitly select Apple Clang, the SDK, and archive tools, clearing Conda compile flags and header/library searches. Removing RPATH from `LDFLAGS` alone does not isolate Conda Clang's default configuration. The dylib install name is `@rpath/libphono_core.dylib`; consumers supply their loader search path, while core embeds no RPATH. Packaging checks ARM64 architecture, the deployment target, C-only exports, and system-library imports, then relocates the SDK and links/runs a pure C CMake consumer without `DYLD_*` overrides. Results are recorded in `build-info.json`; failures stop publication.

Android 配置只使用 NDK 的目标编译与链接参数，不继承 Linux Conda 的头文件、库搜索路径或 RPATH；CI 将 `setup-ndk` 的安装输出显式传给 `ANDROID_NDK_ROOT`，关闭会将相对软链接改为旧 runner 绝对路径的可选 `local-cache`。配置前检查 `clang` / `clang++` 是否实际存在且可执行。Linux 的 GLIBCXX 上限按 GCC 13.2 起的符号版本确定，仍严格检查实际 ELF 需求。

Android configuration uses the NDK's target compile/link flags without inheriting Linux Conda headers, library searches or RPATHs. CI explicitly passes `setup-ndk`'s installed path as `ANDROID_NDK_ROOT` and disables the optional `local-cache`, whose copy can rewrite relative symlinks to absolute paths on a previous runner. Configuration checks that `clang` / `clang++` exist and are executable. The Linux GLIBCXX limit follows the symbol versions introduced in GCC 13.2; actual ELF requirements remain checked.

PR、手动运行和 Release 工作流均在 Linux x86_64、Linux ARM64、Windows x64、macOS ARM64 上构建，并使用 RVQ96 模型目录运行 CTest。Linux x86_64 任务另外交叉编译并安装 Android ARM64 SDK；Android 产物不在此工作流中运行目标设备测试。

PR, manual, and release workflows build Linux x86_64, Linux ARM64, Windows x64, and macOS ARM64, running CTest with the RVQ96 model fixture. The Linux x86_64 job also cross-compiles and installs the Android ARM64 SDK; this workflow does not run Android device tests.

## 维护流程 / Maintainer workflow

完成代码、依赖及版本更新并合并到默认分支后，创建 `vX.Y.Z` 标签，再在 GitHub 发布对应 Release（正式版或预发布均可）。工作流完成构建、测试和 SDK 打包后，发布任务检出该标签及完整 Git 历史，校验版本与默认分支归属，将 CI 产物下载到 `dist/`，再显式上传上述五个平台的 SDK 压缩包。只推送标签不会触发交付；只有上传任务拥有写权限。

After merging code, dependency, and version updates into the default branch, create a `vX.Y.Z` tag and publish its GitHub Release, either stable or prerelease. After building, testing, and packaging, the release job checks out the tag with full Git history, validates the version and default-branch ancestry, downloads CI artifacts into `dist/`, and explicitly uploads the SDK archives for all five platforms above. Pushing a tag alone does not deliver artifacts; only the upload job has write permission.

演示程序保留为源码示例，按[构建指南](zh-cn/build.md)本地编译，不随 Release 发布。

Demos remain source examples for [local builds](en-us/build.md) and are not published in Releases.

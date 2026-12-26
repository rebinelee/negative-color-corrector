# 底片自动校色 App — 技术框架

## 概述

从负片扫描图（已裁切）自动去除 C-41 橙色色罩，输出自然色彩的校色结果。

用户只需要：选正片/负片 → 手动裁切（可选）→ 点校色

---

## 完整校色流程

```
读取负片 (16-bit TIFF, 0-65535)
  → 反相 Invert (pixel = max - pixel)          # 负片转正像，橙红色罩仍在
  → VLM 选点预览：默认做通道补偿 + 智能色阶，Debug 可切换为仅反色或不反色
  → 把预览发给 VLM，VLM 返回 1~3 个中性灰区域的归一化中心坐标 [x, y]
  → 回反相原始图 (原分辨率, 0-65535)，按坐标做「自适应窗口取样」
     (边长 3~11，按「噪声 + 偏置」总误差最小自动选择)
  → 可选：用十字标注的局部图和原图采样数据请 VLM 复核，按模型确认的候选点更新取样
  → 默认等权合并各点的 RGB 均值，Debug 可按 VLM 置信度与窗口质量加权
  → 由参考 RGB 算补偿比例 scale_R/G/B           # 把参考点三通道归一到同一亮度
  → 通道补偿 × scale
  → 智能色阶 (直方图百分位拉伸)
  → 偏色检测与修正（启发式迭代或视觉模型单次修正）
  → 叠加所选风格（暖调沿 R↑+G↑ 的黄色方向）
  → 输出到原始位深
```

**位深说明：** 输入 16-bit (0-65535) 输出仍是 16-bit，输入 8-bit 才输出 8-bit。
发给 VLM 选点的是 8-bit 预览图，默认经过算法白平衡。无论选择哪种预览，负片的参考 RGB 始终从**原分辨率反相图**上取。

**依赖提示：** LZW/Deflate 压缩的 16-bit TIFF 需要 `imagecodecs` 才能解码；
缺失时程序会明确报错并跳过该文件，而不是静默降为 8-bit（避免产出位深错误的结果）。

---

## 系统架构

```
用户界面 (UI)
    │
    ▼
校色引擎 (Engine)
    ├─ 反相模块 (Invert)
    ├─ 色罩分析模块 (Mask Analyzer)
    ├─ 通道补偿模块 (Channel Compensator)
    ├─ 智能色阶模块 (Auto Levels)
    ├─ 偏色检测器 (Color Cast Detector) ← 反馈闭环
    └─ 暖调控制模块 (Warmth Controller)
    │
    ▼
输出模块 (Exporter)
```

---

## 模块详解

### 1️⃣ 反相模块 — Invert

**输入：** 负片 RGB 图像（0-255）
**处理：** `pixel = 255 - pixel`
**输出：** 反相后的近似正像（但色罩还在）

仅负片模式下执行，正片模式直接跳过。

---

### 2️⃣ 色罩分析模块 — Mask Analyzer

**这是整个引擎的核心。**

#### 2.1 中性灰参考点采样

**色罩补偿的核心是找到一处「真实中性灰」作为参考。** 采样逐级回退：

策略 A — VLM 定位中性灰（已配置 API Key 或显式启用免密本地模型时为首选）：
```
1. 默认用非 VLM 算法对反相图做预校色（通道补偿 + 智能色阶），
   生成一张已白平衡的 8-bit 预览图；
2. 把预览发给 VLM，获取 1~3 个中性灰区域的归一化中心坐标 [x, y] 和置信度。
3. 回反相原始图（原分辨率，0-65535 尺度）上，对该坐标做自适应窗口取样
   （边长在 3~11 之间，按「噪声 + 偏置」总误差最小自动选择），
   取各窗口的 RGB 均值与总相对误差。
4. 默认取各点 RGB 的算术平均值。Debug 加权版按以下公式计算。
   每个点的分数 = 置信度 / (1 + 总相对误差 / 0.03)
   各分数除以分数总和得到权重，再对 RGB 均值加权求和。
```

等权和加权共用同一套窗口选择规则。在 3×3 到 11×11 的每个候选窗口内，2×2 子块逐像素滑动，覆盖四条边。程序分别计算 R、G、B 通道的块内标准差和块间均值差异，再汇总估计误差，避免把色罩造成的通道差异计入噪声。

置信度表示模型对材质本身呈中性的把握，范围为 0 到 1。缺失或无效时使用其余有效点的平均置信度。全部缺失或全为零时，仅按窗口质量分配权重。3% 是试验参数，表示窗口相对误差为 3% 时，该点的分数减半。单点权重始终为 100%。

逐通道自动色阶会抵消大部分通道增益变化。多点加权时，程序沿用等权参考计算的黑白场，再把同一组色阶应用到加权结果和单点预览。参考点按模型返回的有效顺序编号，Web 校色报告会列出各点的置信度与综合权重（最多 3 点）。

策略 B — 边缘片基采样（VLM 失败 / 未配置 Key 时）：
```
取样区域：上/下/左/右四条边缘中「最均匀」的一侧（通常是未曝光片基）
计算该区域 R/G/B 均值 → mask_R, mask_G, mask_B
```

策略 C — 全局灰世界假设（最终兜底）：
```
取全图 R/G/B 均值作为参考
```

#### 2.2 补偿比例计算

```
// 对参考点在反相空间做中性化
inv_R = 255 - ref_R
inv_G = 255 - ref_G
inv_B = 255 - ref_B

target = (inv_R + inv_G + inv_B) / 3

scale_R = target / inv_R
scale_G = target / inv_G
scale_B = target / inv_B
```

---

### 3️⃣ 通道补偿模块 — Channel Compensator

**输入：** 反相后的图像 + 补偿比例
**处理：** 每通道乘以对应比例

```python
result_R = clamp(input_R × scale_R, 0, 255)
result_G = clamp(input_G × scale_G, 0, 255)
result_B = clamp(input_B × scale_B, 0, 255)
```

**输出：** 色罩基本消除的近似正像

---

### 4️⃣ 智能色阶模块 — Auto Levels

每通道独立做直方图拉伸：

```
对 R/G/B 各通道：
  lo = percentile(channel, 0.2%)    // 去掉极端暗点
  hi = percentile(channel, 99.8%)   // 去掉极端亮点
  new_channel = clamp((channel - lo) × 255 / (hi - lo), 0, 255)
```

这一步恢复对比度，避免色罩去除后画面发灰。

**参数建议：**
- 底线百分位：0.1% ~ 0.5%（可配置）
- 顶线百分位：99.5% ~ 99.9%（可配置）

---

### 5️⃣ 偏色检测与修正 — Color Cast Detector

检测器使用色阶拉伸后的图像。先完成纠偏，再叠加所选风格，避免检测器把用户想保留的暖色当作偏色抵消。

- 启发式检测根据中性灰区域的 RGB 偏差判断方向。每轮按偏色程度反向调整通道增益，最多检测 10 次。低于容忍度、没有偏色或纠偏方向翻转时停止。
- 视觉模型只检测一次，达到阈值时修正一次，不再请求模型复测。报告和日志中的 `final_cast` 保留叠加风格前的末次检测值。
- 两种方式每次调整各通道的幅度均不超过 3%。例如黄偏程度为 1 时，第一轮将红、绿各降低 1.5%，蓝提高 3%。

---

### 6️⃣ 暖调控制 — Warmth Controller

暖调沿黄色方向同时提高红、绿通道并降低蓝通道。冷调则提高蓝通道。以自然暖调为例，强度 `strength` 在 0 到 2 之间，标准值为 1。

```python
gains = 1 + np.array([0.04, 0.02, -0.06], dtype=np.float32) * strength
result = np.clip(image * gains, 0, max_val)
```

处理过程保留浮点精度，最后量化到原图位深。8 位和 16 位的 `max_val` 分别为 255 和 65535。各风格系数见[暖调风格选项](#暖调风格选项)。

---

### 7️⃣ 最终修饰

```python
// 可选
饱和度 = clamp(原饱和度 × 1.05~1.15)
对比度 = clamp(原对比度 × 1.03~1.08)
```

建议让用户可调节力度，或提供「自动优化」开关。

---

## 数据流总图

```
用户导入图片
    │
    ▼
┌──────────────────────────────────┐
│  手动操作区                       │
│  ├─ 选 负片/正片                  │
│  └─ 手动裁切（可选）              │
└──────┬───────────────────────────┘
       │
       ▼
┌──────────────────────────────────┐
│  校色引擎（自动）                 │
│                                  │
│  1. 反相（负片时）               │
│      │                          │
│  2. 色罩分析 ←─── 采样参考点     │
│      │                          │
│  3. 通道补偿                     │
│      │                          │
│  4. 智能色阶                     │
│      │                          │
│  5. 偏色检测与修正               │
│      │                          │
│  6. 暖调控制                     │
│      │                          │
│      ▼                          │
│  7. 最终修饰                     │
└──────┬───────────────────────────┘
       │
       ▼
    显示 + 导出
```

---

## 技术栈建议

| 层 | 推荐 |
|----|------|
| 图像处理 | Python + Pillow / OpenCV / NumPy |
| AI 偏色模型 | 轻量 CNN（MobileNet 量级）或直接复用 VL 模型判断 |
| GUI | 如果是桌面 App：PyQt / Tkinter 或 Electron |
| 如果是 Web 应用：Flask/FastAPI 后端 + 前端上传 |

---

## 边缘情况处理

| 情况 | 处理方式 |
|------|---------|
| 黑白负片 | 用户选正片模式，跳过色罩补偿（但可选反转） |
| 片基边缘被裁掉 | 切换到画面内中性灰检测（策略 B） |
| 画面里没有中性灰 | 回退到灰世界假设（策略 C）+ AI 反馈矫正 |
| 严重欠曝/过曝 | 智能色阶参数放宽，AI 检测优先 |
| 扫描偏色（V500 等自带色偏）| 两道补偿：先校扫描仪偏色，再做色罩补偿 |

---

## 文件说明

| 文件 | 用途 |
|------|------|
| `core/engine.py` | 校色引擎主入口 |
| `core/invert.py` | 反相模块 |
| `core/mask_analyzer.py` | 色罩分析 + 补偿比例计算 |
| `core/channel_comp.py` | 通道补偿 |
| `core/auto_levels.py` | 智能色阶 |
| `core/warmth.py` | 暖调控制 |
| `core/cast_detector.py` | AI 偏色检测器 |
| `ui/` | 用户界面层 |
| `config.py` | 默认参数配置 |
| `main.py` | 启动入口 |

---

## 当前完成状态

| 模块 | 状态 |
|------|------|
| `core/invert.py` | ✅ 反相 |
| `core/mask_analyzer.py` | ✅ 色罩分析（三策略） |
| `core/channel_comp.py` | ✅ 通道补偿 |
| `core/auto_levels.py` | ✅ 智能色阶 |
| `core/warmth.py` | ✅ 暖调控制（4预设） |
| `core/cast_detector.py` | ✅ 启发式 + VL API + 工厂模式 |
| `core/engine.py` | ✅ 校色引擎（含反馈闭环） |
| `core/credential_store.py` | ✅ API Key 安全存储 |
| `core/config_manager.py` | ✅ JSON5 配置管理 |
| `core/model_provider.py` | ✅ 多 Provider 管理 |
| `core/pipeline.py` | ✅ CLI 与 Web UI 共用的配置覆盖和服务路由 |
| `core/image_io.py` | ✅ 共用 RGB 读写与 16 位 TIFF / PNG 导出 |
| `main.py` | ✅ CLI 入口 |
| `ui/app.py` | ✅ Gradio Web UI |

## 效果对比

两组图从左到右依次为底片原图、Lightroom 人工校色和 VLM 综合校色。人工校色图来自 `IMG181.JPG` 和 `IMG182.JPG`。VLM 校色使用对应的 16 位底片扫描文件 `IMG181-2.TIF` 和 `IMG182-2.TIF`。

`gemini-4-hydrogen` 在每张预览图中选取 3 个中性灰参考点，程序在原片上采样并校色。思考强度为 `high`，色阶两端各裁剪 `0.2%`，暖调关闭（`-w none`）。

### IMG181-2（室内便签墙）

![IMG181-2 室内便签墙，底片原图、人工校色与 VLM 综合校色对比](labeled_181_cn.jpg)

### IMG182-2（户外街景）

![IMG182-2 户外街景，底片原图、人工校色与 VLM 综合校色对比](labeled_182_cn.jpg)

### 中性灰多点预览

下表保留引入置信度加权前的等权示例。第一行对应上方两张对比图最右侧的 VLM 综合校色结果。其余三行分别用黄色标出当前参考点，单点预览沿用综合结果的色阶，只改变通道补偿。

| 选点 | 室内便签墙 · 底片 | 室内便签墙 · 校色 | 户外街景 · 底片 | 户外街景 · 校色 |
| :---: | :---: | :---: | :---: | :---: |
| **综合** | ![IMG181-2 室内便签墙，底片上的三个参考点](docs/reference-points/img181-2-combined-scan.webp) | ![IMG181-2 室内便签墙，三个参考点的综合校色预览](docs/reference-points/img181-2-combined-color.webp) | ![IMG182-2 户外街景，底片上的三个参考点](docs/reference-points/img182-2-combined-scan.webp) | ![IMG182-2 户外街景，三个参考点的综合校色预览](docs/reference-points/img182-2-combined-color.webp) |
| **参考点 1** | ![IMG181-2 室内便签墙，底片上高亮显示参考点 1](docs/reference-points/img181-2-point-1-scan.webp) | ![IMG181-2 室内便签墙，仅用参考点 1 的校色预览](docs/reference-points/img181-2-point-1-color.webp) | ![IMG182-2 户外街景，底片上高亮显示参考点 1](docs/reference-points/img182-2-point-1-scan.webp) | ![IMG182-2 户外街景，仅用参考点 1 的校色预览](docs/reference-points/img182-2-point-1-color.webp) |
| **参考点 2** | ![IMG181-2 室内便签墙，底片上高亮显示参考点 2](docs/reference-points/img181-2-point-2-scan.webp) | ![IMG181-2 室内便签墙，仅用参考点 2 的校色预览](docs/reference-points/img181-2-point-2-color.webp) | ![IMG182-2 户外街景，底片上高亮显示参考点 2](docs/reference-points/img182-2-point-2-scan.webp) | ![IMG182-2 户外街景，仅用参考点 2 的校色预览](docs/reference-points/img182-2-point-2-color.webp) |
| **参考点 3** | ![IMG181-2 室内便签墙，底片上高亮显示参考点 3](docs/reference-points/img181-2-point-3-scan.webp) | ![IMG181-2 室内便签墙，仅用参考点 3 的校色预览](docs/reference-points/img181-2-point-3-color.webp) | ![IMG182-2 户外街景，底片上高亮显示参考点 3](docs/reference-points/img182-2-point-3-scan.webp) | ![IMG182-2 户外街景，仅用参考点 3 的校色预览](docs/reference-points/img182-2-point-3-color.webp) |

在 Web UI 中，直接点击原图上的圆环或编号即可查看单点预览。选择「综合校色」可切回综合预览，下载文件始终使用综合结果。

---

## 快速开始

```bash
# 安装依赖，包含 16 位 TIFF 和 PNG 编解码
python -m pip install -r requirements.txt

# CLI 校色（负片，无色偏）
python main.py scan.tiff -w none

# CLI 校色（负片，自然暖调）
python main.py scan.tiff -w natural

# CLI 校色（正片 + Kodak Gold 暖调）
python main.py scan.tiff --film-type positive --warmth kodak_gold

# 文件夹批量校色
python main.py ./scans/ -w none

# 文件夹递归校色（含子文件夹）
python main.py ./scans/ -r -w none

# 指定导出文件名（仍保存到原目录的 _corrected/，适合对比测试）
python main.py scan.tiff -w none --filename comparison_high.tiff

# 用 VLM 定位中性灰并检测偏色，关闭风格叠加（需 OpenRouter API Key）
python main.py scan.tiff -w natural --disable-warmth -d vlm_api --model "openai/gpt-4o-mini"

# 设置模型思考强度（auto/off/minimal/low/medium/high）
# auto 使用模型默认值；off 显式关闭思考
# 注意：Gemini 3.1 Lite 支持完全关闭；3.5 Lite 无法完全关闭，off 使用最低档 minimal
python main.py scan.tiff -d vlm_api --model "openai/gpt-5" --reasoning-effort high
python main.py scan.tiff -d vlm_api --model "openai/gpt-5" --reasoning-effort off

# 指定 Provider 定位中性灰，跳过最终偏色检测
python main.py scan.tiff -w none -d vlm_api --provider openrouter
python main.py scan.tiff -w none -d vlm_api --provider gemini
python main.py scan.tiff -w none -d vlm_api --provider openai
python main.py scan.tiff -w none -d vlm_api --provider deepseek
# DeepSeek 默认模型: deepseek-flash；Key 可用环境变量 DEEPSEEK_API_KEY

# 本地 OpenAI 兼容服务，模型名换成服务实际提供的视觉模型 ID
# -w none 只用模型定位中性灰，跳过最终偏色检测
python main.py scan.tiff -w none -d vlm_api --provider local --api-base http://127.0.0.1:1234/v1 --model my-vision-model

# 使用默认的 Ollama 地址 http://localhost:11434/v1，定位中性灰、检测偏色后叠加自然暖调
python main.py scan.tiff -w natural -d vlm_api --provider local --model llava

# 自定义 OpenAI 兼容接口（配合 config.json5 的 custom_api_base）
python main.py scan.tiff -w none -d vlm_api --provider custom --model my-model

# 使用 Gemini 定位中性灰（需 Gemini API Key）
python main.py scan.tiff -w none -d vlm_api --api-key YOUR_KEY --model gemini-2.0-flash --api-base https://generativelanguage.googleapis.com/v1beta/openai

# Web UI
python -m pip install "gradio>=4.22.0"
python -X utf8 main.py --gui
```

`local` 适用于 Ollama、LM Studio、llama.cpp、vLLM 等提供 OpenAI 兼容接口的本地或局域网服务。服务需支持 `/chat/completions`，模型需能读取 `image_url` 中的 Base64 图片并按提示返回 JSON。基础地址应包含服务要求的路径（通常是 `/v1`），也可以直接填写完整的对话地址。默认模型为 `llava`。旧命令和配置中的 `ollama` 仍可用。

`--provider auto` 会将任意端口的 `localhost`、IPv4 回环地址和 `[::1]` 识别为本地服务。局域网地址请显式指定 `--provider local`。选择 `-d vlm_api` 或开启参考点复核时，本地服务可免密调用。如需鉴权，可传入 `--api-key` 或在配置中设置 `providers.local_api_key`。该字段接受字符串或 `null`，留空或填 `null` 表示无密钥。

如需在本机接口使用已保存的自定义密钥，请在配置中设置 `providers.custom_api_base`，或将 `detector.provider` 设为 `custom` 并填写 `detector.api_base`。仅在 CLI 或网页临时切换到 `custom` 不会把自定义密钥发送给原先配置的本地服务。

CLI 全部处理成功时退出码为 `0`。指定的输入路径不存在，或任一图片读取、校色、保存失败时，CLI 会向标准错误输出原因，继续处理其余图片，最后返回 `1`。批量处理会汇总实际处理的图片中成功和失败的张数。命令行参数用法错误返回 `2`。

CLI 和 Web UI 调用视觉模型定位中性灰、判断偏色时，均使用 `temperature=0.1` 来减少重复处理时的结果波动。若接口返回 HTTP 400 或 422 并指出温度参数不受支持，程序会省略该参数重试一次。输出长度沿用服务端默认值。

### 模型复核参考点

在 `~/.negative-corrector/config.json5` 的 `detector` 对象中设置 `review_points: true`，即可启用十字局部图复核。默认值为 `false`。配置文件和 Python 接口都只接受布尔值，给 `"false"` 加引号会触发校验错误。也可以用 `--review-points` 临时开启，或在网页「模型与服务」中将「模型复核参考点」设为「开启」。

**模型复核优先于 Debug 局部优化。** 开启复核时，即使配置了 `debug.refine_points: true` 或传入 `--refine-points`，程序也会跳过本地 16 px 搜索。其他 Debug 功能照常生效。关闭复核后，程序重新按原有 Debug 设置执行，无需改回配置文件。

```bash
# 沿用配置文件中的模型和密钥，跳过最终偏色检测
python main.py scan.tiff -w none --review-points

# 临时关闭配置中的复核
python main.py scan.tiff -w none --no-review-points
```

复核无需开启 Debug 或最终偏色检测，使用与首次选点相同的服务、模型和超时设置。模型需要同时支持图片输入和 OpenAI 兼容的函数调用。复核没有固定的总轮数。模型可继续试采新位置，直到主动调用 `confirm_points`。每轮都会向同一服务发送请求，耗时和费用随轮数增加。

**初选看全图，复核看局部。** 初选仍向模型发送完整的 JPEG 预览。复核时，程序为每个参考点截取 65×65 个预览像素，按最近邻放大 5 倍，标上编号和黄色十字，再拼成一张 PNG 发送。图像边缘用深色补齐，十字交点始终位于局部图中心。模型同时收到坐标、置信度、原图窗口大小、RGB 均值和采样误差。网页预览保留原来的圆环，复核标记不写入缓存或导出图片。

1. 程序按原图像素对初选点去重。同一像素只保留第一个有效点，避免重复计权。程序依次为保留的点编号、采样并生成十字局部图。
2. 模型可调用 `inspect_points` 试采。每轮最多试 6 个位置，偏移从十字交点算起，半径为 16 个预览像素。偏移 1 个预览像素对应局部图上的 5 个像素。程序在全分辨率正像上重新取样。只有误差降低、每个通道的均值变化按 8 位折算不超过 24 级且位置未被占用的候选才有可选编号。
3. 同一个原图像素只测量一次。同一参考点的不同偏移若落在同一个原图像素上，也会复用候选编号。模型可以从所有轮次中选择合格的候选，调用 `confirm_points` 确认，空数组表示全部保留。普通文字不会触发确认。无效编号、重复选点或坐标冲突会反馈给模型，允许它继续试采或重新确认。

若连续 5 轮没有取得新的原图测量结果，也没有有效确认，程序会停止复核以避免重复计费。越界、位置已占用和重复采样都不会重置计数。新测量即使未通过色差或误差检查也会重置计数。停滞、接口请求失败或超时时，程序标明「模型复核未完成」，保留整组初选点，仍跳过本地局部优化。首次选点没有有效结果时，直接沿用片基和灰世界回退流程。

同一次复核中，工具定义保持固定，候选编号随试采结果返回，便于服务端复用请求前缀。若接口明确拒绝温度参数且省略后请求成功，本次复核的后续轮次也会省略它。下一张图片重新使用默认请求参数。

CLI 和网页报告显示确认及移动数量。开启 Debug 后，可在日志中查看 `review_points`、`inspect_points`、`confirm_points` 和 `point_review` 事件。等权、加权和单点预览共用最终坐标。窗口误差下降代表采样更稳定，无法保证材质本身是中性灰。

### Debug 调试

`debug.enabled` 是统一开关，默认关闭。开启后，每张输入图都会记录完整日志，导出文件名标明调试配置。关闭后，所有调试选项都暂时失效，按等权校色、沿用原文件名且不写日志。

在 `~/.negative-corrector/config.json5` 顶层可以分别设置总开关与调试选项。

```json5
{
  debug: {
    enabled: true,
    reference_weighting: "equal", // 默认等权，可改为 weighted 或 both
    vlm_preview: "heuristic", // 默认启发式初步校色，可改为 invert 或 original
    refine_points: false, // 仅在 detector.review_points 关闭时执行本地局部优化
  },
}
```

CLI 用 `--debug` 开启、`--no-debug` 关闭。Web UI 每批校色时读取配置文件的 `debug` 段，页面不显示调试设置。单独设置调试选项不会开启 Debug。

#### VLM 选点预览

开启 Debug 后，用 `--vlm-preview` 或 `debug.vlm_preview` 切换中性灰选点时发给模型的图像。例子中的 `-w none` 跳过最终偏色检测，方便单独比较选点效果。

```bash
python main.py IMG308.tif -w none --debug --vlm-preview invert
python main.py IMG308.tif -w none --debug --vlm-preview original
```

| CLI / `debug.vlm_preview` | 处理方式 | 负片预览 | 等权导出示例 |
| --- | --- | --- | --- |
| `heuristic`（默认） | 启发式初步校色 | 反色、通道补偿、智能色阶 | `IMG308_debug_equal.tif` |
| `invert` | 仅反色 | 只反色，保留偏色 | `IMG308_debug_equal_invert.tif` |
| `original` | 原图（不反色） | 保留扫描时的负片颜色 | `IMG308_debug_equal_original.tif` |

三种模式都发送 8 位 JPEG 预览，提示词会说明图像处理方式。正片始终跳过反色，`invert` 与 `original` 发出相同的正片图像。这两种模式会将像素范围在 0–1 的浮点 TIFF 映射到 0–255。切换预览可能改变模型选点，实际取样、正式校色和最终偏色检测仍沿用原流程。未启用 VLM 选点时，预览设置不影响校色。

可与 `--reference-weighting both` 组合使用。非默认模式的图片、日志和 ZIP 文件名都会附加 `_invert` 或 `_original`。

#### 参考点局部优化（16 px + 原图复核）

关闭模型复核并开启 Debug 后，把 `debug.refine_points` 设为 `true`，或使用以下命令。用 `--no-refine-points` 可临时关闭配置文件中的 `debug.refine_points`。

```bash
python main.py IMG308.tif -w none --no-review-points --debug --refine-points --reference-weighting both
```

模型仍按所选预览方式定位。程序在本机用启发式初步校色 JPEG（最长边 2048 px）搜索每个有效参考点周围 16 px 内的候选位置，无需额外调用模型。每隔 2 px 比较 13×13 窗口的平坦度、色差和移动距离。

只有预览综合评分降低超过 10%，且全分辨率原图上的自适应采样误差也降低时，才考虑移动。预览和原图分别比较移动前后的各通道均值，按 8 位折算后每个通道的变化都不能超过 24 级。若候选位置与任一原始参考点或已采纳的候选点落在同一个原图像素上，则保留原点。误差降低只表示采样更稳定，不能保证材质为中性色。

等权和加权共用优化后的坐标。日志中的 `point_refinement` 记录原点、候选点、误差、原图最大通道变化、像素冲突和是否采纳。没有有效 VLM 选点时沿用原有回退流程。仅当本地局部优化选项生效时，调试文件名才追加 `_refined`，例如 `IMG308_debug_weighted_invert_refined.tif`。

#### 中性灰参考点对照

调试选项 `debug.reference_weighting` 控制参考点合并方式。增加测试样本时，推荐一次导出两版，避免两次请求模型选到不同的位置。

```bash
python main.py IMG308.tif -w none --debug --reference-weighting both
```

| CLI 参数 | Web UI 设置 | 导出文件名 |
| --- | --- | --- |
| `--no-debug` | 总开关关闭 | `IMG308.tif` |
| `--debug --reference-weighting equal` | 开启，等权 | `IMG308_debug_equal.tif` |
| `--debug --reference-weighting weighted` | 开启，加权 | `IMG308_debug_weighted.tif` |
| `--debug --reference-weighting both` | 开启，同时导出两版 | 同时生成上面两份调试文件 |

两版共用一次 VLM 选点、同一组采样窗口和等权黑白场。若启用最终偏色检测，`both` 只检测等权结果，两版使用相同的修正量。单独运行 `weighted` 时会检测加权结果。只有一个有效点、各点权重相同或回退到本地算法时，两版图像相同。

调试后缀也适用于 `--filename`、`-o` 和 Web 自定义名称。并行调试时，程序用临时锁文件预留整组文件名。遇到占用或同名结果时，图片和日志一起换号，例如 `IMG308_2_debug_equal.tif`、`IMG308_2_debug_weighted.tif` 和 `IMG308_2_debug_both.log`。Web 可在「切换对比图片」中切换版本，打包下载保留各自的文件名。

#### 调试日志

每张输入图生成一份 UTF-8 `.log` 文件，每行是一条 JSON 记录。CLI 把日志写到导出目录，Web 可单独下载或随 ZIP 打包。勾选「批量处理时同时生成 ZIP」后，即使整批图片都处理失败，只要有两份或更多日志，也会生成 ZIP。调试关闭时不写日志。

- `equal` 和 `weighted` 分别生成 `IMG308_debug_equal.log` 和 `IMG308_debug_weighted.log`。`both` 共用 `IMG308_debug_both.log`，其中两条 `result` 记录分别标明模式、点位权重、参考 RGB 与通道补偿。
- `result.cast_source` 标明偏色检测来源。`self` 表示本版独立检测，`shared_equal` 表示加权版沿用了等权版的偏色反馈，`skipped` 表示跳过检测。后两种情况下，日志中 `iterations` 为 0，`final_cast` 为 `null`。
- 日志从读图前开始，记录时间、累计耗时、生效配置、输入尺寸与位深、缓存、模型提示词与回答、重试与回退、采样窗口误差、色阶、偏色反馈、暖调和导出结果。读图或导出失败时可查看 `failure` 记录中的错误和调用栈。
- 日志不保存 API 密钥、请求头、图片本体或模型的独立推理字段。程序在解析和记录回答前会移除正文中的 `<think>`、`<thinking>` 和 `<reasoning>` 推理块。未标记的推理文本、文件名、模型对场景的描述和异常中的本机路径可能包含私人信息，分享前请检查。

### Web UI 与配置

Web UI 最低支持 Gradio 4.22.0，建议新环境安装最新版。旧版 Gradio 在 Windows 上导入时可能按系统编码读取源码，启动时加上 `-X utf8` 可避免解码失败。

在独立的 Python 3.11 虚拟环境中，可用以下命令复测最低版本。测试会启动本机服务，检查首页后关闭服务。

```bash
python -m pip install -r tests/requirements-gradio-min.txt
python -X utf8 -m unittest discover -s tests -p test_gradio_startup.py
```

打开 [本机校色页面](http://127.0.0.1:7860)，选择图片或整个文件夹（含子目录），每批最多 40 张。点击「开始校色」后可切换图片对比原图和结果。「下载校色结果」提供原分辨率文件。网页预览为 8 位，最长边 1600 像素。

右上角可以选择「跟随系统」「浅色」或「深色」。默认随系统实时切换，手动选择保存在当前浏览器中。切换外观不会重新加载图片或触发校色，对照区始终使用深灰背景。

**暖调实时预览** 位于对比图下方。完成一次校色后，选择风格或拖动强度滑块（0–2，步长 0.01），右侧图像会立即更新。两项下拉框均为「跟随配置」时，拖动滑块会开启叠加，配置为 `none` 时使用自然暖调。强度调到 0 或关闭「叠加暖调」即可对照未叠加的效果。

切图、切参考点时保留当前暖调设置。浏览器在纠偏后的缩图上试色，拖动滑块不会调用模型，也不会改写文件。**再次点击「开始校色」才会更新下载、ZIP 和报告**，这一步会重新执行选点和纠偏。预览与导出可能因缩图、位深、高光裁剪和重新选点而略有差异。

VLM 选中的中性灰参考点会标在原图预览上。8 位和 16 位无符号整数图片有 2–3 个有效点时，点击原图上的圆环、连线或编号即可切换单点预览。当前标注会变黄，「中性灰参考点」也会同步选中对应编号。你也可以在这里切换编号或选回「综合校色」。点击标注以外的区域不会改变预览。

浮点 TIFF 或有效点超过 3 个的图片保留坐标标记和综合预览，不提供单点切换。全部有效点均参与综合校色。

单点预览只替换通道补偿，依次沿用综合结果的色阶、偏色修正和暖调，无需再次请求模型。切换图片时恢复综合预览。下载、ZIP 和校色报告始终使用综合结果，导出图不含标记。[查看室内和户外的多点预览对比](#中性灰多点预览)。

Web UI 和 CLI 每批都重新读取 `~/.negative-corrector/config.json5`，也可以用环境变量 `NCC_CONFIG_PATH` 指向其他配置文件。首次使用会生成默认文件。两端共用同一套配置解析、服务路由和校色引擎。

- 下拉框选择「跟随配置」、数字或文本留空时沿用配置。显式选择 `auto`、关闭暖调、输入 `0` 等都会覆盖对应字段。「恢复配置文件设置」清除页面覆盖项。页面操作不会改写已有配置。
- 胶片、暖调开关、风格、强度和色阶裁剪来自 `correction`。检测方式、迭代次数、偏色容忍度、服务商、模型、思考强度、地址和超时来自 `detector`。超时对色罩分析和最终偏色检测均生效。
- 直接选择风格即可临时叠加。手动关闭「叠加暖调」优先。选择「无色偏」会移除预览中的风格，下次校色时同时跳过偏色检测。即使跳过检测或选择启发式算法，已配置可用密钥时仍会发送预览图进行色罩分析。选择「视觉模型 API」和「本地 (OpenAI 兼容)」可免密运行。
- 自动选择服务商时先按 API 地址匹配，再按模型名推断。只读取目标服务的密钥。切换服务时如需忽略 `detector.api_base`，勾选「地址留空时改用所选服务的默认地址」。自定义服务默认使用 `providers.custom_api_base`。
- 保存的自定义密钥仅用于同协议、主机和端口的地址。切换到其他来源时，请输入该服务对应的临时密钥。页面不显示已保存密钥，临时密钥在本批次结束或修改服务、地址、模型时清空。
- 单张可修改导出文件名，留空沿用原名。16 位结果支持 TIFF 或 PNG。勾选「批量处理时同时生成 ZIP」可一次下载全部成功结果。浏览器通过下载保存文件，CLI 仍默认写入输入目录下的 `_corrected/`。

以下是本地 OpenAI 兼容服务的 `config.json5` 示例。免密时可省略 `providers`。如需鉴权，在启动前设置环境变量 `LOCAL_API_KEY`。切换协议、主机或端口后，程序不会转发已保存的本地密钥。

```json5
{
  providers: {
    local_api_key: "${LOCAL_API_KEY}",
  },
  detector: {
    mode: "vlm_api",
    provider: "local",
    api_base: "http://127.0.0.1:1234/v1",
    model: "my-vision-model",
    timeout: 60,
  },
  correction: {
    film_type: "negative",
    warmth_style: "none",
    levels_percentile: 0.2,
  },
}
```

### 预处理缓存

与模型无关的预处理结果会缓存到配置文件所在目录的单个 SQLite 数据库：

```text
~/.negative-corrector/cache/preprocess/
├─ preprocess-v3.db       # 原图与预处理参数的 hash -> 预处理预览 JPEG
├─ preprocess-v3.db-wal   # SQLite WAL（运行时出现）
└─ preprocess-v3.db-shm
```

缓存内容是供 VLM 定位中性灰区域的 8-bit 预览图（最长边 2048、JPEG q90）。命中后只省去预览生成步骤，负片仍会反相并在原分辨率下采样。

缓存在反相前按原图像素、胶片类型和 VLM 预览模式查询。只有启发式初步校色还会区分色阶裁剪比例。仅更换模型、Provider 或思考强度会复用预览，仍会分别调用各自模型。缓存默认上限 1024 MB，超出后按最久未用顺序淘汰。

本次更新调整了预览位深处理，缓存键升级到 v4。首次处理会重新生成预览，旧条目仍在同一个 `preprocess-v3.db` 中按容量自动淘汰，无需手动清理。

```powershell
$env:NCC_CACHE_MAX_MB = "512"
```

需要强制重算时，删除该目录即可；首次运行新版时会自动清理旧版 `preprocess-v1/2-*.jpg` 与 `index.json`。临时关闭缓存可设置：

```powershell
$env:NCC_DISABLE_CACHE = "1"
```

### 暖调风格选项

默认关闭风格叠加。命令行和网页的临时选择不会写回配置。

| 目的 | 命令行示例 | 网页操作 |
|------|------------|----------|
| 按配置文件处理 | 省略暖调参数 | 保持「跟随配置」 |
| 纠偏后叠加自然暖调 | `-w natural -s 1` | 选「自然暖调」，强度填 1 |
| 纠偏后不叠加风格 | `-w natural --disable-warmth` | 选「自然暖调」，关闭「叠加暖调」 |
| 只叠加风格，跳过纠偏 | `-w natural --max-iter 0` | 选「自然暖调」，迭代次数填 0 |
| 跳过纠偏和风格 | `-w none` | 选「无色偏」 |

单独使用 `--enable-warmth` 或选择「开启」会启用配置中的风格。若配置风格为 `none`，本次改用 `natural`。显式选择 `none` 始终跳过偏色检测和风格。强度为 0 只关闭风格。以上操作均保留原有的色罩分析和中性灰选点流程。

若要固定启用，请在 `correction` 中将 `warmth_enabled` 设为布尔值 `true`，`warmth_style` 设为下表中的非 `none` 风格，`warmth_strength` 设为 0 到 2 之间的数值。下表给出强度为 1 时的增益。

| 参数 | 效果 | R调整 | G调整 | B调整 |
|------|------|-------|-------|-------|
| `-w none` | 跳过偏色检测与风格 | 0% | 0% | 0% |
| `-w natural` | 自然暖调（默认）| +4% | +2% | -6% |
| `-w kodak_gold` | Kodak Gold 风格 | +6% | +3% | -8% |
| `-w fuji_superia` | Fuji Superia 风格 | +3% | +1% | -5% |
| `-w cool` | 冷调 | 0% | 0% | +2% |

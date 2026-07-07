# LVLM 数据增强流水线 — 完整流程文档

## 目录

1. [概述](#1-概述)
2. [输入格式](#2-输入格式)
3. [处理流程](#3-处理流程)
4. [Step 1: 主体方位 (subject_position)](#4-step-1-主体方位-subject_position)
5. [Step 2: 主体描述 (subject_description)](#5-step-2-主体描述-subject_description)
6. [Step 3: 客体描述 (object_descriptions)](#6-step-3-客体描述-object_descriptions)
7. [Step 4: 空间关系 (spatial_relations)](#7-step-4-空间关系-spatial_relations)
8. [Step 5: 最终句子 (final_sentence)](#8-step-5-最终句子-final_sentence)
9. [ODVG 输出组装](#9-odvg-输出组装)
10. [模型回落机制](#10-模型回落机制)
11. [错误处理与文件分流](#11-错误处理与文件分流)
12. [输出格式](#12-输出格式)

---

## 1. 概述

本流水线将无人机航拍图像的 bbox 标注数据增强为结构化的 ODVG (Object-Directed Visual Grounding) 格式，通过大视觉语言模型 (LVLM) 为每个目标生成细粒度自然语言描述。

**设计原则**：分步骤、可回溯。每一步都有状态记录，出错可精确回滚到任意步骤。

**模型层级**：
- 主模型：`qwen-vl-plus`
- 高级回落模型：`qwen3-vl-plus`（仅当主模型返回 "unknown" 属性时触发）

---

## 2. 输入格式

每行一条 JSON，存储在 `data/<dataset>.jsonl`：

```json
{
  "filename": "2291_9999938_00000_d_0000036.jpg",
  "height": 788,
  "width": 1400,
  "subject": {
    "regions": {
      "bbox": [56.6, 207.7, 214.0, 264.4],
      "phrase": "A white and yellow bus"
    },
    "requires_reference": true
  },
  "object": {
    "regions": [
      {"bbox": [113.8, 264.1, 180.2, 285.1]}
    ]
  }
}
```

**字段说明**：

| 字段 | 类型 | 说明 |
|------|------|------|
| `filename` | str | 图像文件名 |
| `width` / `height` | int | 图像像素尺寸 |
| `subject.regions.bbox` | [x1,y1,x2,y2] | 主体边界框 (xyxy 格式) |
| `subject.regions.phrase` | str | 原始标注描述（**不会传给 LVLM**，避免偏差） |
| `subject.requires_reference` | bool | 是否有客体需要描述 |
| `object.regions[].bbox` | [x1,y1,x2,y2] | 各客体边界框 |

---

## 3. 处理流程

```
输入 JSONL
    │
    ▼ 首次运行：复制输入 → _working.jsonl
    │ 后续运行：从 _working.jsonl 继续处理
    │
    ▼ 逐条读取 _working.jsonl
    │
    ├─── Step 1: subject_position     (规则计算，不调 LVLM)
    ├─── Step 2: subject_description   (LVLM 主体描述)
    ├─── Step 3: object_descriptions   (LVLM 客体描述，逐个)
    ├─── Step 4: spatial_relations     (规则 + LVLM 兜底)
    └─── Step 5: final_sentence        (LVLM 合成 caption)
    │
    ▼ 组装 ODVG 输出
    │
    ├── 正常完成     → _completed.jsonl
    ├── 未知属性残留 → _unknown.jsonl (高级模型也无法识别)
    └── 异常崩溃     → _error.jsonl
```

**状态追踪**：每条数据的每个步骤状态（pending / in_progress / completed / failed / rolled_back）持久化在 `_step_states.jsonl` 中，支持断点续跑和精确回滚。

**速度控制**：`requests_per_minute: 30`，`delay_between_entries: 1.0` 秒。

---

## 4. Step 1: 主体方位 (subject_position)

### 目的
判定主体在图像九宫格中的位置，纯规则计算，不调用 LVLM。

### 九宫格定义

```
        col=0        col=1        col=2
        (left)       (center)     (right)
       +------------+------------+------------+
row=0  | top-left   | top-center | top-right  |
(top)  |            |            |            |
       +------------+------------+------------+
row=1  |center-left |  center    |center-right|
(center)|           |            |            |
       +------------+------------+------------+
row=2  |bottom-left |bottom-ctr  |bottom-right|
(bottom)|           |            |            |
       +------------+------------+------------+
```

每列宽度 = image_width / 3
每行高度 = image_height / 3

### 判断逻辑 (`compute_grid_position`)

```
判断 bbox 的左上角和右下角分别在哪个 cell

  如果两个角在同一个 cell 内：
    → 用 bbox 中心点确定最终 cell

  如果两个角跨越了 cell（大型 bbox）：
    → 遍历所有涉及的 cell
    → 计算 bbox 在每个 cell 中的重叠面积
    → 返回重叠面积最大的 cell
```

### 索引映射

```python
_GRID_LABELS = ["top-left", "top-center", "top-right",
                "center-left", "center", "center-right",
                "bottom-left", "bottom-center", "bottom-right"]
#              row*3+col → 索引
```

### 边界处理
- `x2 - 1e-6`：防止 x2 恰好等于 image_width 时 `int(width / h_third)` 溢出为 3
- 50/50 均分两个 cell 时返回第一个迭代到的 cell（确定性行为）

---

## 5. Step 2: 主体描述 (subject_description)

### 目的
调用 LVLM 对红色 bbox 标注的主体进行细粒度描述。

### 流程

```
1. 在原始图像上绘制主体 bbox（红色框）→ 临时标注图
2. 渲染 subject_description.txt prompt
3. 调用主模型 (qwen-vl-plus)
4. 解析 JSON 响应 → {"phrase": "...", "attributes": {...}}
5. 检查是否有 "unknown" 属性
   ├─ 无 → 继续
   └─ 有 → 调用高级模型 (qwen3-vl-plus) 重试
        ├─ 成功 → 替换结果
        └─ 仍失败 → 保留原结果，标记 has_persistent_unknowns
```

### LVLM 输入
- 图像：原始图像 + 红色 bbox 标注框
- 不传入原始 phrase（避免偏差）
- Prompt 要求返回 JSON

### LVLM 输出格式

```json
{
  "phrase": "a yellow and white bus",
  "attributes": {
    "color": "yellow",
    "size": "large",
    "type": "bus",
    "category": "vehicle"
  }
}
```

### Attributes 字段

| 字段 | 说明 | 可接受值 |
|------|------|----------|
| `color` | 主色调 | white, dark blue, silver-gray, red, black, green, yellow, unknown 等 |
| `size` | 相对画面大小 | small (<2%), medium (2%-8%), large (>8%) |
| `type` | 具体类型 | sedan, SUV, bus, truck, box truck, delivery van, bicycle, person, building 等 |
| `category` | 宽泛大类 | vehicle, building, tree, person, road, water, farmland, greenery, sign/billboard, traffic-facility, streetlight, bridge, parking-lot, construction-site, fence/wall, other |

### 多颜色规则
- `color` 填主色（面积最大）
- `phrase` 体现完整颜色组合（如 "a white-roofed red sedan"）

### JSON 解析容错
- 成功解析 → 直接使用
- JSON 格式错误（markdown 围栏、额外文本、嵌套括号）→ `extract_json()` 自动清洗
- 完全无法解析 → fallback：`{"phrase": raw_text, "attributes": {"color":"unknown",...}}`

---

## 6. Step 3: 客体描述 (object_descriptions)

### 目的
逐个客体调用 LVLM 进行描述，每次只在图像上绘制一个蓝色 bbox。

### 流程

```
对每个客体 bbox：
  1. 在原始图像上绘制该客体的蓝色 bbox → 临时标注图
  2. 渲染 object_description.txt prompt
  3. 调用主模型
  4. 解析 JSON → {"phrase": "...", "attributes": {...}}
  5. 检查 "unknown" → 有则调用高级模型重试
```

### 关键约束
- **逐一遍历**：每次只画一个蓝色框，确保 LVLM 不会混淆多个客体
- 输出格式与 Step 2 完全一致
- 客体数量 = 0 时（requires_reference=false），跳过此步骤，产出空列表

---

## 7. Step 4: 空间关系 (spatial_relations)

这是流水线中最复杂的步骤，分三层判断。

### 整体流程

```
对每个客体：
  │
  ├─ classify_relation(subject_bbox, object_bbox)  ← 规则判断
  │     │
  │     ├─ certain=True  → 规则直接产出结果
  │     │
  │     └─ certain=False → 绘制双 bbox 标注图 → 调 LVLM → 解析 JSON
  │
  ▼
全部客体完成后 → _find_direction_conflicts() → 冲突检测
  │
  ├─ 无冲突 → 完成
  └─ 有冲突 → _resolve_direction_conflicts() → LVLM 重判各冲突客体
```

### 7.1 规则判断 (`classify_relation`)

核心方法：**边缘范围比较法**（extent-based），辅以中心点角度交叉验证。

#### 7.1.1 边缘范围比较法 (`_classify_by_extents`)

比较两个 bbox 的**四条边缘**在 X 轴和 Y 轴上的位置关系：

```
X 轴判断：
  O.right_edge <= S.left_edge + 5px    → O 在 S 左边  (x_rel = "left")
  O.left_edge  >= S.right_edge - 5px   → O 在 S 右边  (x_rel = "right")
  否则                                  → X 轴重叠     (x_rel = "overlap")

Y 轴判断：
  O.bottom_edge <= S.top_edge + 5px    → O 在 S 上方  (y_rel = "above")
  O.top_edge    >= S.bottom_edge - 5px → O 在 S 下方  (y_rel = "below")
  否则                                  → Y 轴重叠     (y_rel = "overlap")
```

**九格组合映射**：

| Y轴 \ X轴 | left | overlap | right |
|------------|------|---------|-------|
| **above** | upper-left | above | upper-right |
| **overlap** | left | **overlapping** | right |
| **below** | lower-left | below | lower-right |

#### 7.1.2 判据优先级

按以下顺序逐层过滤，任一判据返回 `uncertain` 即停止：

```
C1  IoU 重叠检查
    ├─ IoU > 0.1 (10%)              → uncertain "overlapping"
    └─ 通过                          → 继续

C2  主体零面积检查
    ├─ subject_diag < 1e-9          → uncertain "zero area"
    └─ 通过                          → 继续

PRIMARY  边缘范围分类 (_classify_by_extents)
    ├─ 方向 = "overlapping"          → uncertain "bboxes overlap both axes"
    └─ 方向 ≠ "overlapping"          → 继续

S1  角度交叉验证 (_directions_agree)
    ├─ extents 与 angle 方向不一致    → uncertain "extent vs angle disagree"
    └─ 一致                          → 继续

S2  距离过近检查
    ├─ center_dist/subject_diag < 0.3
    │   且 _is_edge_clear() 不通过    → uncertain "proximity too close"
    └─ 通过                          → 继续

S3  扇区边界检查
    ├─ angle 在扇区边界 ±5° 内       → uncertain "angle near sector boundary"
    └─ 通过                          → certain ✓
```

#### 7.1.3 角度交叉验证 (`_directions_agree`)

确保基于边缘的方向与基于中心点角度的方向不矛盾：

```
extents="below"   → angle 必须在 {below, lower-left, lower-right} 中
extents="right"   → angle 必须在 {right, upper-right, lower-right} 中
extents="upper-right" → angle 必须在 {above, upper-right, right} 中
angle="near"       → 自动通过（角度本身就不确定）
```

#### 7.1.4 边缘接触豁免 (`_is_edge_clear`)

当 bbox 在方向上明确分离时（如客体紧贴主体下方），即使中心距离很近也认为方向是确定的：

```
方向是 "below"         → O.top    >= S.bottom - 5px  → 通过（客体下方边缘接触）
方向是 "above"         → O.bottom <= S.top + 5px     → 通过
方向是 "right"         → O.left   >= S.right - 5px   → 通过
方向是 "left"          → O.right  <= S.left + 5px    → 通过
对角线也按主导轴检查
```

### 7.2 LVLM 兜底

当规则返回 `certain=False` 时：

1. 绘制双 bbox 标注图（主体红色 + 该客体蓝色）
2. 渲染 `spatial_relation.txt` prompt，包含：
   - 主体和客体的描述短语
   - 规则不确定的原因
   - **坐标轴约束**（right=X大, left=X小, above=Y小, below=Y大）
   - **禁朝向词**（禁 "front/behind/前方/后方"）
3. 调用主模型
4. 解析 JSON 响应

LVLM 返回格式：
```json
{
  "relation": "below",
  "phrase": "the white car is below the yellow bus"
}
```

LVLM 解析失败 → fallback 到规则结果，标记 `method: "lvlm_fallback_rule"`

### 7.3 方向冲突检测 (`_find_direction_conflicts`)

规则判断完成后，检查是否有多个客体被判为**完全相同的方向词**：

```
对全部客体的 relation 分组
  ├─ "near" → 忽略（"near" 本身表示不确定）
  └─ 其他方向（left, right, below, upper-right 等）
       ├─ 每个方向只有 1 个客体 → 无冲突
       └─ 某方向有 ≥2 个客体 → 触发冲突
```

### 7.4 冲突解决 (`_resolve_direction_conflicts`)

对每个冲突客体**单独调用 LVLM**：

1. 绘制主体红框 + **所有冲突客体的蓝框**在同一张图上
2. 渲染 prompt，告知 LVLM 存在方向冲突
3. LVLM 返回该客体的独立方向判断
4. 标记 `method: "lvlm_conflict"`

### 7.5 关系短语生成 (`compute_relation_phrase`)

```
direction → 短语模板
  "right"  → "{obj} is to the right of {sub}"
  "below"  → "{obj} is below {sub}"
  "upper-right" → "{obj} is to the upper right of {sub}"
  ...
  "near" → "{obj} is near {sub}"
```

---

## 8. Step 5: 最终句子 (final_sentence)

### 目的
将前 4 步的所有信息组合为一句自然语言 caption。

### 有客体场景

```
输入：
  subject_position: "top-left"
  subject_description: "a yellow and white bus"
  object_descriptions: "a white car with a blue roof"
  subject_object_relations: "the white car is below the yellow bus"

输出 caption：
  "In the top-left of the aerial view, a yellow and white bus is parked,
   with a white car featuring a blue roof located below it."
```

### 无客体场景

```
输入：
  subject_position: "bottom-right"
  subject_description: "a black sedan"

输出 caption：
  "In the bottom-right of the aerial view, a black sedan is visible alone."
```

### 关键约束

- **主客体关系不可颠倒**：空间关系短语是权威的，LVLM 不可改写方向
- 主体必须是句子的核心参照点
- 结构：`"In [position], [subject] is …, with [obj1] to its [dir], and [obj2] to its [dir]."`
- 使用坐标方向词，禁朝向词

---

## 9. ODVG 输出组装

`_process_entry` 的最后一步，将各步骤的中间结果组装为最终输出格式。

### 组装逻辑

```
augmented = {
  subject_position: "top-left"                 (str)
  subject_description: {phrase, attributes}    (dict)
  object_descriptions: [{phrase, attributes}]  (list[dict])
  spatial_relations: [{relation, method, phrase}]  (list[dict])
  final_sentence: "In the top-left..."          (str)
}

↓ 带 isinstance() 防护的类型转换
↓ 缺失字段用 DEFAULT_ATTRIBUTES 填充

entry = {
  caption: str
  image: {filename, width, height}
  subject: {bbox, phrase, attributes, global_position}
  objects: [{bbox, phrase, attributes, spatial_relation: {relation, method}}]
  pipeline_metadata: {pipeline_version, output_format, model, completed_at, steps_completed}
}
```

### 关键防护

- `isinstance(result, dict)` 检查兼容旧 state 文件中的字符串格式结果
- `isinstance(result, str)` → 包装为 `{"phrase": str, "attributes": DEFAULT}`
- `.get()` with defaults 防止缺失字段
- 清理旧输入 keys（filename/height/width/subject/object）避免与 ODVG keys 冲突

---

## 10. 模型回落机制

### 触发条件

Step 2 或 Step 3 完成后，检查描述结果：

```python
_has_unknowns(desc):
    category == "other"                        → 触发
    color/size/type/category == "unknown"      → 触发
```

### 回落流程

```
主模型 (qwen-vl-plus) 返回结果
    │
    ├─ 无 unknown → 正常输出
    │
    └─ 有 unknown → _retry_description_with_advanced()
         │
         ├─ 高级模型 (qwen3-vl-plus) 返回结果
         │    ├─ 无 unknown → 替换原结果，正常输出
         │    └─ 有 unknown → 保留，标记 has_persistent_unknowns
         │
         └─ 高级模型调用失败 → 保留原结果
```

### 输出分流

```
has_persistent_unknowns == False → _completed.jsonl
has_persistent_unknowns == True  → _unknown.jsonl
```

---

## 11. 错误处理与文件分流

### 三级容错

| 级别 | 触发条件 | 处理方式 |
|------|----------|----------|
| **Step 级** | 单个步骤异常 | 记录 step 状态为 FAILED，继续下一步 |
| **Entry 级** | 图像找不到等致命错误 | 记录日志 + traceback，移入 _error.jsonl |
| **JSON 解析失败** | LVLM 返回非 JSON | log warning + 使用 fallback 值，不中断 |

### 输出文件矩阵

| 文件 | 条件 | 说明 |
|------|------|------|
| `_completed.jsonl` | 正常完成 | 主输出 |
| `_unknown.jsonl` | 高级模型也无法识别 | 属性含 "unknown"，需人工审核 |
| `_error.jsonl` | 流程异常崩溃 | image 缺失、API 持续失败等 |
| `_working.jsonl` | 待处理 | 流水线从中逐条读取 |
| `_step_states.jsonl` | 步骤追踪 | 持久的步骤状态，支持断点续跑和回滚 |

---

## 12. 输出格式

完整 schema 参见 `templates/output_has_obj.json` 和 `templates/output_no_obj.json`。

### 有客体示例

```json
{
  "caption": "In the top-left of the aerial view, a yellow and white bus is parked, with a white car featuring a blue roof located below it.",
  "image": {
    "filename": "2291_9999938_00000_d_0000036.jpg",
    "width": 1400,
    "height": 788
  },
  "subject": {
    "bbox": [56.6, 207.7, 214.0, 264.4],
    "phrase": "a yellow and white bus",
    "attributes": {
      "color": "yellow",
      "size": "large",
      "type": "bus",
      "category": "vehicle"
    },
    "global_position": "top-left"
  },
  "objects": [
    {
      "bbox": [113.8, 264.1, 180.2, 285.1],
      "phrase": "a white car with a blue roof",
      "attributes": {
        "color": "white",
        "size": "small",
        "type": "car",
        "category": "vehicle"
      },
      "spatial_relation": {
        "relation": "below",
        "method": "rule"
      }
    }
  ],
  "pipeline_metadata": {
    "pipeline_version": "2.0.0",
    "output_format": "odvg",
    "model": "qwen-vl-plus",
    "completed_at": "2026-07-05T13:53:06",
    "steps_completed": [
      "subject_position",
      "subject_description",
      "object_descriptions",
      "spatial_relations",
      "final_sentence"
    ]
  }
}
```

### 无客体示例

与有客体格式完全一致，仅 `objects: []`，caption 描述场景中仅有主体。

### spatial_relation.method 可取值

| 值 | 含义 |
|------|------|
| `rule` | 规则直接判定，确定且无冲突 |
| `lvlm` | 规则不确定，LVLM 判定 |
| `lvlm_conflict` | 方向冲突，LVLM 重判 |
| `lvlm_fallback_rule` | LVLM 调用了但 JSON 解析失败，回落规则结果 |

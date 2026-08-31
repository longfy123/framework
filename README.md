# 整体框架

本研究面向**基于卫星图像或航拍图像的基站流量时间序列生成任务**。不同于直接学习从图像到数值时间序列的映射关系，我们引入**文本作为中间语义模态**，用于连接静态城市环境特征与动态流量模式之间较大的语义鸿沟。

整体框架包含五个主要模块：**时序语义生成与反思、图像语义生成、跨模态语义对齐与图像文本优化、语义原型知识库构建，以及原型增强的扩散生成**。

前面三个模块分别构建可靠的时序文本表示与图像文本表示，并进一步使二者在流量相关语义上实现对齐。随后，基于已经对齐的图像文本与时序文本建立知识库，使一个图像语义可以对应多个具有相似模式的历史时序语义。最后，通过从历史真实时间序列中学习得到的 prototype representation，与检索得到的时序文本共同作为条件，引导扩散模型生成目标基站流量时间序列。

---

## 1. 时序语义生成与反思

第一个模块的目标是将数值形式的基站流量时间序列转换为能够准确描述其动态特征的文本语义表示。

首先构建一个初始的 **TS Template Pool**。该模板池可以直接借鉴 BRIDGE 中提供的时间序列模板，并进一步针对基站流量任务进行扩展。不同模板分别从不同角度描述时间序列特征，例如峰值出现时间、峰值强度、峰值数量、周期性、工作日与周末差异、夜间基线、波动程度、突发性以及长期变化趋势等。

对于训练集中的每条时间序列，首先利用若干候选模板生成初始 TS Text。为了判断生成的文本是否准确地描述了原始时间序列，引入一个 **Backtracking Agent** 进行文本回推时序的任务。

这一过程可以有两种实现形式。

第一种方式是直接进行 Text-to-TS Reasoning。Agent 根据输入的 TS Text，反推出其对应的时间序列特征，例如峰值位置、趋势、周期、波动模式等，再与真实时间序列进行比较。

第二种方式是构造正负样本判别任务。给定一条 TS Text，同时提供真实时间序列和若干具有不同模式的负样本时间序列，由 Agent 判断哪条序列与文本描述最匹配。

Backtracking Agent 的表现会进一步输入给 **TS Reflection Agent**。Reflection Agent 判断当前模板或文本中哪些时间序列属性描述正确，哪些属性存在缺失、歧义或错误，并给出具体的修改建议。

随后由 **TS Refine Agent** 根据 Reflection Agent 的反馈，对当前文本或者对应模板进行重新组织和修改。

整个过程不断迭代，直到满足预设的语义一致性阈值，或者达到最大 Reflection 轮数。

最终，对于训练数据中的每条时间序列 \(Y_i\)，可以得到对应的 Refined TS Text：

$$
Y_i \rightarrow T_i^{ts},
$$

其中 \(Y_i\) 表示真实基站流量时间序列，\(T_i^{ts}\) 表示经过 Reflection 与 Refine 后得到的最终时序语义描述。

---

## 2. 图像语义生成

第二个模块负责从基站对应的卫星图像或航拍图像中提取城市环境语义。

与 TS Text 不同，Image Text 的目标并不是直接描述流量模式，而是描述能够从图像中观察到的、可能对基站流量产生影响的**相对静态城市环境属性**。

首先构建一个初始的 **Image Template Pool**。不同模板分别关注不同的城市环境属性，例如：

建筑密度、建筑类型、道路密度、道路等级、绿化面积比例、土地利用组成、POI 类型及分布、城市功能属性，以及基站的空间位置信息等。

对于每一个基站图像，利用视觉语言模型按照对应模板提取环境属性。

与此同时，可以进一步加入外部信息，例如 POI 数据以及位置编码。这样可以补充仅依靠卫星图像难以准确判断的功能属性与空间属性。

因此，对于基站图像 \(I_i\)，首先得到一个初始图像文本：

$$
I_i \rightarrow T_{i,0}^{img}.
$$

其中，\(T_{i,0}^{img}\) 表示利用初始 Image Template 生成的图像环境描述。

这一阶段暂时**不单独进行 Image Text Reflection**。

原因在于，Image Text 是否真正有效，并不能仅通过图像自身进行判断。我们的最终目标并不是生成一个视觉描述准确的 caption，而是生成一个**能够解释和支持其对应流量模式的城市环境语义表示**。

因此，Image Text 的 Evaluation 与 Reflection 被放到后续的跨模态语义对齐模块中完成。

---

## 3. 跨模态语义对齐与 Image Text Refine

这一模块是整个方法的核心。

虽然图像和时间序列对应的是同一个基站，但是两种模态生成的文本处于完全不同的语义空间。

例如，Image Text 可能描述：

“区域建筑密度较高，商业 POI 集中，道路连通性较强，并存在大型交通设施。”

而 TS Text 可能描述：

“工作日上午存在明显流量峰值，下午维持较高水平，夜间快速下降，同时工作日周期性较强。”

显然，这两段文本不能直接通过词汇或 embedding similarity 判断是否匹配。

因此，我们引入一个中间的**流量需求语义表示**，用于连接城市环境语义与动态流量语义。

首先，由一个 **Image Semantic Reasoning Agent** 根据初始 Image Text，将静态城市环境特征转化为结构化的流量相关语义。

例如：

商业功能集中可能意味着较强的日间活跃需求；

住宅区域可能对应明显的早晚活动变化；

交通枢纽可能带来更强的通勤流量与突发波动；

混合功能区域可能对应更复杂的全天多峰流量模式。

因此，可以表示为：

$$
T_{i,0}^{img}
\rightarrow
D_i^{img},
$$

其中 \(D_i^{img}\) 表示从城市环境推理得到的 **Traffic Demand Semantics**。

随后，将 \(D_i^{img}\) 和对应真实时间序列得到的 Refined TS Text \(T_i^{ts}\) 输入给 **Alignment Agent**。

Alignment Agent 并不要求两者在文本上完全一致，而是从多个预定义的流量语义维度判断是否匹配，例如：

峰值活动特征、主要活跃时间段、周期性、基础流量水平、波动程度、工作日与周末差异、功能活动模式等。

Alignment Agent 输出一个整体 Alignment Score，同时输出不同属性维度上的匹配结果。

如果 Alignment Score 高于设定阈值，则认为当前 Image Text 能够较好地表达与真实流量相关的城市环境特征。

如果 Alignment Score 较低，则由 **Image Reflection Agent** 分析问题来源。

Reflection Agent需要判断：

当前 Image Text 中是否缺少关键城市属性；

某些属性是否过于笼统；

某些模板是否要求了与流量关系较弱的视觉特征；

或者模板是否缺少能够解释 TS Pattern 的城市功能属性。

随后，Reflection Agent 给出具体修改建议，由 **Image Refine Agent** 对 Image Text 以及必要时对应的 Image Template 进行修改。

这一过程不断迭代，直到 Alignment Score 达到阈值，或者达到最大 Reflection 轮数。

因此，这一步同时完成了三个任务：

**Image Text 与 TS Text 的跨模态语义对齐；**

**Image Text 的 Evaluation 与 Reflection；**

**Image Template 的自动优化与沉淀。**

---

### Image Template 的沉淀机制

为了避免 Image Template 在训练过程中不断被修改，需要建立稳定模板机制。

可以将模板池划分为：

**Candidate Template Pool**

和

**Stable Template Pool**。

新生成或经过 Reflection 修改的模板首先进入 Candidate Template Pool。

当一个模板在多个不同基站样本上连续成功实现 Image–TS Semantic Alignment，例如成功次数超过阈值 \(N_s\)，则说明该模板具备一定泛化能力。

此时，将其加入 Stable Template Pool，并将模板固定。

一旦模板进入 Stable Template Pool，后续某一个样本使用该模板对齐失败时，**不再修改该模板本身**。

而是尝试：

切换到其他 Stable Template；

使用其他 Candidate Template；

或者基于当前失败案例生成新的 Candidate Template。

这样可以避免因为个别异常样本导致已经验证有效的模板发生灾难性修改。

最终，对于每个训练样本，我们建立：

$$
I_i
\rightarrow
T_i^{img}
\leftrightarrow
T_i^{ts},
$$

其中 \(T_i^{img}\) 表示最终经过语义对齐和 Reflection 得到的 Refined Image Text。

---

## 4. 语义原型知识库构建

完成 Image–TS Semantic Alignment 后，原始数据集中天然存在：

$$
(T_i^{img},T_i^{ts})
$$

这样的对应关系。

但是，一个城市环境并不一定只能对应唯一的一种流量模式。

例如，两个在视觉和功能上高度相似的商业区域，其流量时间序列虽然不会完全相同，但可能具有相似的峰值结构、周期特征以及整体活动规律。

因此，如果只保留原始数据中的一对一 Image–TS Pair，会导致每个 Image Text 能够提供的 Traffic Prior 过于单一。

为此，我们进一步建立一个**Semantic Prototype Knowledge Base**，使得：

$$
\text{一个 Image Text}
\rightarrow
\text{多个可能的 TS Pattern}.
$$

具体而言，使用一个 Frozen Text Encoder 对所有 Refined Image Text 进行编码：

$$
z_i^{img}
=
E_{img}(T_i^{img}).
$$

对于当前 Image Text，根据 embedding similarity 在训练集其他 Image Text 中进行检索。

选择 Top-\(K\) 个最相似的 Image Text，并将这些相似 Image Text 所对应的 TS Text 作为额外的时间序列模式先验。

因此，一个知识库条目可以表示为：

$$
\mathcal K_i=
\left\{
T_i^{img},
(T_{i,1}^{ts},w_{i,1}),
(T_{i,2}^{ts},w_{i,2}),
\dots,
(T_{i,K}^{ts},w_{i,K})
\right\}.
$$

其中：

\(T_i^{img}\) 是当前图像文本；

\(T_{i,k}^{ts}\) 是与其城市环境语义高度相关的历史 TS Text；

\(w_{i,k}\) 是对应真实时间序列的 Prototype Weight。

这里非常重要的一点是：

**TS Text 与 Prototype Weight 应当作为一个整体绑定存储。**

也就是说，知识库真正存储的不是：

$$
Image Text \rightarrow TS Text,
$$

而是：

$$
\boxed{
Image Text
\rightarrow
\{TS Text + Prototype Weight\}_{1:K}
}
$$

这样在推理阶段检索某一个历史 Traffic Pattern 时，可以同时获得：

显式的语义模式，即 TS Text；

隐式的数值模式，即 Prototype Weight。

因此，Knowledge Base 本质上是一个**多模态流量模式库**。

---

## 5. Prototype Representation Learning 与 Diffusion Generation

在最后一个模块中，借鉴 BRIDGE 的思想，引入一组 numerical prototype base vectors，用于表示自然语言无法完整描述的细粒度时序模式。

假设初始化 \(M\) 个正交的 Base Vectors：

$$
B=
\{b_1,b_2,\dots,b_M\}.
$$

对于训练集中的真实时间序列 \(Y_i\)，首先利用 TS Encoder 进行编码：

$$
z_i^{ts}
=
E_{ts}(Y_i).
$$

同时，对对应的 Refined TS Text 进行编码：

$$
z_i^{text}
=
P(E_{text}(T_i^{ts})),
$$

其中 \(E_{text}\) 可以是 Frozen Text Encoder，而 \(P\) 是一个可训练的 MLP Projection。

随后，将：

$$
z_i^{ts}
$$

和

$$
z_i^{text}
$$

共同输入到一个 Prototype Assignment Network：

$$
w_i
=
A(z_i^{ts},z_i^{text}).
$$

输出：

$$
w_i=
[w_{i1},w_{i2},...,w_{iM}],
$$

即当前真实时间序列在所有 Prototype Base Vectors 上的权重。

最终得到该时间序列对应的 Prototype Representation：

$$
p_i=
\sum_{m=1}^{M}
w_{im}b_m.
$$

因此，所有时间序列共享相同的一组 Base Vectors，但是不同时间序列通过不同的 Prototype Weight 得到不同的 Prototype Representation。

Prototype Assignment Network、TS Encoder 与 Diffusion Model 可以联合训练。

这样，Prototype Weight 会逐渐学习到 TS Text 无法完全表达的数值模式差异。

可以将二者理解为：

**TS Text 负责表达显式、可解释的语义模式；**

**Prototype 负责补充隐式、细粒度的数值时间序列模式。**

---

# Diffusion 的条件输入

对于目标基站 \(i\)，最终输入 Diffusion Model 的条件主要包括三类信息。

第一类是：

$$
T_i^{img},
$$

即当前目标基站的 Refined Image Text，用于提供目标城市环境信息。

第二类是从 Knowledge Base 检索得到的：

$$
\{T_{i,k}^{ts}\}_{k=1}^{K},
$$

即多个可能的历史 Traffic Semantic Patterns。

第三类是这些 TS Pattern 对应的 Prototype Representation：

$$
\{p_{i,k}\}_{k=1}^{K}.
$$

因此最终生成可以表示为：

$$
\hat Y_i
=
Diffusion
\left(
T_i^{img},
\{T_{i,k}^{ts}\}_{k=1}^{K},
\{p_{i,k}\}_{k=1}^{K}
\right).
$$

其中：

Image Text 告诉模型：

**“这个地方是什么样的。”**

TS Text 告诉模型：

**“类似城市环境通常可能出现什么样的流量模式。”**

Prototype Representation 则告诉模型：

**“这些流量模式在真实数值空间中具体是什么样的。”**

最终三者共同引导 Diffusion 生成新的目标基站流量时间序列。

---

# 训练阶段

训练阶段的完整流程可以分为以下几个部分。

首先，对于训练集中的真实时间序列，进行：

$$
TS
\rightarrow
TS\ Text
\rightarrow
Reflection
\rightarrow
Refined\ TS\ Text.
$$

随后，对于对应图像进行：

$$
Image
\rightarrow
Initial\ Image\ Text.
$$

之后进行核心的跨模态语义对齐：

$$
Image\ Text
\rightarrow
Traffic\ Demand\ Semantics
\leftrightarrow
TS\ Text.
$$

通过 Alignment、Reflection 和 Refine 得到最终：

$$
Refined\ Image\ Text.
$$

所有 Refined Image Text 和 Refined TS Text 用于建立 Knowledge Base。

与此同时，真实 TS 经过：

$$
TS Encoder
+
TS Text Encoder
\rightarrow
Prototype Assignment
\rightarrow
Prototype Weight,
$$

得到对应的 Prototype Weight，并与 TS Text 一起存入 Knowledge Base。

最后进行 Diffusion Model 训练。

---

# 推理阶段

对于一个新的基站图像 \(I_q\)，整个推理过程可以表示为：

$$
I_q
\rightarrow
T_q^{img}
\rightarrow
E(T_q^{img})
\rightarrow
Retrieve(\mathcal K)
$$

随后得到：

$$
\{
T_{q,1}^{ts},
T_{q,2}^{ts},
\dots,
T_{q,K}^{ts}
\}
$$

以及：

$$
\{
w_{q,1},
w_{q,2},
\dots,
w_{q,K}
\}.
$$

进一步根据 Prototype Weight 得到：

$$
\{
p_{q,1},
p_{q,2},
\dots,
p_{q,K}
\}.
$$

最后：

$$
\boxed{
\hat Y_q=
Diffusion
(
T_q^{img},
T_{q,1:K}^{ts},
p_{q,1:K}
)
}
$$

生成目标基站流量时间序列。

需要特别注意：

测试阶段**不能再使用 TS Encoder 计算当前样本自身的 Prototype Weight**，因为此时真实目标 TS 并不存在。

因此，最自然的实现方式就是直接使用 Knowledge Base 中检索得到的历史 TS 对应的 Prototype Weight。

---

# 最终完整流程

整个方法最终可以归纳为：

$$
\boxed{
Image
\rightarrow
Refined\ Image\ Semantics
\rightarrow
Semantic\ Retrieval
\rightarrow
TS\ Semantic\ Patterns
+
Numerical\ Prototypes
\rightarrow
Diffusion
\rightarrow
Traffic\ Time\ Series
}
$$

从直观上来说，整个方法不是让模型直接从图像“猜”时间序列，而是分为三个层次完成生成。

第一层：

**城市环境语义。**

回答：

“这个基站周围是什么样的城市环境？”

第二层：

**历史流量模式知识。**

回答：

“类似城市环境下，历史上通常可能出现哪些流量模式？”

第三层：

**数值时序原型。**

回答：

“这些流量模式在具体数值空间中是什么样的？”

最终由 Diffusion 将这三种信息统一结合起来，生成新的基站流量时间序列。

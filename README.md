# MiniMind-补充说明版
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

### 项目简介
本开源项目基于官方 [MiniMind](https://github.com/jingyaogong/minimind) 进行优化与补充，核心目标是从0开始实现超轻量语言模型 **MiniMind** 的全流程训练与部署：
- 模型极致轻量化：最小版本仅25.8M，体积约为 GPT-3 的 $\frac{1}{7000}$，普通个人GPU即可快速训练；
- 全流程开源实现：基于PyTorch原生重构大模型核心模块，涵盖拓展共享混合专家(MoE)、数据集清洗、预训练(Pretrain)、监督微调(SFT)、LoRA微调、直接偏好优化(DPO)、强化学习训练(RLAIF: PPO/GRPO等)、模型蒸馏等完整流程；
- 新手友好：既是可直接运行的LLM工程，也是从0入门大语言模型的实战教程。

> ⚠️ 说明：本文档非官方文档，是基于实际实践经验的补充与优化，核心内容建议参考 [官方MiniMind项目](https://github.com/jingyaogong/minimind)。

### 硬件环境
推荐使用 **RTX 4090D (24GB)** GPU（本人实测环境为AutoDL平台，单价1.88元/小时），可高效完成25.8M小模型的全流程训练。
- AutoDL官网：[https://www.autodl.com/home](https://www.autodl.com/home)

### 环境配置
克隆项目后，执行以下命令安装依赖：
```bash
cd MiniMind-Supplementary-Explanation-Version
pip install -r requirements.txt
```

## 数据集下载
MiniMind训练数据集下载地址： [ModelScope](https://www.modelscope.cn/datasets/gongjy/minimind_dataset/files) | [HuggingFace](https://huggingface.co/datasets/jingyaogong/minimind_dataset/tree/main)

> 无需全部clone，可单独下载所需的文件

将下载的数据集文件放到`./dataset/`目录下（✨为推荐的必须项）

```bash
./dataset/
├── dpo.jsonl (55MB, ✨)
├── lora_identity.jsonl (22.8KB)
├── lora_medical.jsonl (34MB)
├── pretrain_hq.jsonl (1.6GB, ✨)
├── r1_mix_1024.jsonl (340MB)
├── rlaif-mini.jsonl (1MB, ✨)
├── sft_1024.jsonl (5.6GB)
├── sft_2048.jsonl (9GB)
├── sft_512.jsonl (7.5GB)
└── sft_mini_512.jsonl (1.2GB, ✨)
```

<details style="color:rgb(128,128,128)">
<summary>注：各数据集简介</summary>

* `dpo.jsonl`✨ --RLHF阶段数据集（已精简优化，适合快速训练）
* `lora_identity.jsonl` --自我认知数据集（例如：你是谁？我是minimind...），推荐用于lora训练（亦可用于全参SFT，勿被名字局限）
* `lora_medical.jsonl` --医疗问答数据集，推荐用于lora训练（亦可用于全参SFT，勿被名字局限）
* `pretrain_hq.jsonl`✨ --预训练数据集，整合自匠数科技（推荐设置`max_seq_len≈320`）
* `r1_mix_1024.jsonl` --DeepSeek-R1-1.5B蒸馏数据，每条数据字符最大长度为1024（推荐设置`max_seq_len≈720`）
* `rlaif-mini.jsonl` --RLAIF训练数据集，从SFT数据集中随机采样1万条高质量对话，用于PPO/GRPO/SPO等强化学习算法训练
* `sft_1024.jsonl` --整合自Qwen2.5蒸馏数据（是sft_2048的子集），每条数据字符最大长度为1024（推荐设置`max_seq_len≈650`）
* `sft_2048.jsonl` --整合自Qwen2.5蒸馏数据，每条数据字符最大长度为2048（推荐设置`max_seq_len≈1400`）
* `sft_512.jsonl` --整合自匠数科技SFT数据，每条数据字符最大长度为512（推荐设置`max_seq_len≈350`）
* `sft_mini_512.jsonl`✨ --极简整合自匠数科技SFT数据+Qwen2.5蒸馏数据（用于快速训练Zero模型），每条数据字符最大长度为512（推荐设置`max_seq_len≈340`）


训练参数`max_seq_len`目前指的是tokens长度，而非绝对字符数。
本项目tokenizer在中文文本上大约`1.5~1.7 字符/token`，纯英文的压缩比在`4~5 字符/token`，不同数据分布会有波动。
数据集命名标注的“最大长度”均为字符数，100长度的字符串可粗略换算成`100/1.5≈67`的tokens长度。

例如：

* 中文：`白日依山尽`5个字符可能被拆分为[`白日`,`依`,`山`,`尽`] 4个tokens；
* 英文：`The sun sets in the west`24个字符可能被拆分为[`The `,`sun `,`sets `,`in `,`the`,`west`] 6个tokens

“推荐设置”给出了各个数据集上最大tokens长度的粗略估计。
须知max_seq_len可以激进/保守/均衡地调整，因为更大或更小均无法避免副作用：一些样本短于max_seq_len后被padding浪费算力，一些样本长于max_seq_len后被截断语意。

在 `算力效率` <---> `语义完整性` 之间找到一个平衡点即可

</details>


![dataset](./images/dataset.jpg)

<details style="color:rgb(128,128,128)">
<summary>说明 & 推荐训练方案</summary>

* MiniMind2 Series均经过共约20GB语料训练，大约4B tokens，即对应上面的数据组合训练结果（开销：💰💰💰💰💰💰💰💰，效果：😊😊😊😊😊😊）

* 想要最快速度从0实现Zero模型，推荐使用`pretrain_hq.jsonl` + `sft_mini_512.jsonl` 的数据组合，具体花销和效果可查看下文表格（开销：💰，效果：😊😊）

* 推荐具备一定算力资源或更在意效果的朋友可以考虑前者完整复现MiniMind2；仅有单卡GPU或在乎短时间快速复现的朋友强烈推荐后者；

* 【折中方案】亦可选择例如`sft_mini_512.jsonl`、`sft_1024.jsonl`中等规模数据进行自由组合训练（开销：💰💰💰，效果：😊😊😊😊）。

</details>

### 核心代码修改
为提升代码的可运行性和路径鲁棒性，对核心文件做了以下关键修改（所有修改处均标注 `修改部分` 便于识别）：

#### 1. `trainer_utils.py`
优化路径配置方式，使用绝对路径替代相对路径，避免运行目录不一致导致的文件找不到问题：
```python
def init_model(lm_config, from_weight='pretrain', 
               tokenizer_path=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'model'),
               save_dir=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'out'),
               device='cuda'):
```

#### 2. `train_pretrain.py`
- 新增项目根目录自动识别逻辑：
  ```python
  _base_dir = os.path.dirname(os.path.abspath(__file__))  # trainer目录
  _project_dir = os.path.abspath(os.path.join(_base_dir, '..'))  # minimind项目根目录
  ```
- 统一替换所有硬编码的相对路径为基于项目根目录的绝对路径（包括 checkpoint 保存目录、模型输出目录、数据集路径等），例如：
  ```python
  # 原代码
  lm_checkpoint(..., save_dir='../checkpoints')
  # 修改后
  lm_checkpoint(..., save_dir=os.path.join(_project_dir, 'checkpoints'))
  ```

#### 3. `train_grpo.py`
修复代码逻辑错误，保证GRPO训练的正确性：
```python
def get_per_token_logps(mdl, input_ids, n_keep):
    input_ids = input_ids.detach().clone()
    logits = mdl(input_ids, logits_to_keep=n_keep + 1).logits[:, :-1, :]
    target_ids = input_ids[:, -n_keep:]
    log_probs = logits.log_softmax(dim=-1)
    per_token_logps = torch.gather(log_probs, 2, target_ids.unsqueeze(2)).squeeze(2)
    return per_token_logps

# 损失函数修正
per_token_loss = -(per_token_logps * advantages.unsqueeze(1) - args.beta * per_token_kl)
```

> 其他训练脚本（如SFT/DPO/PPO等）均做了类似的路径优化，确保在任意目录下运行都不会出现路径错误。

### 实验流程与耗时
基于单卡4090D的实测耗时参考（不同数据集训练1-2个epoch）：

| 训练阶段       | 数据集                | 数据大小 | 训练轮数 | 预计耗时  |
|----------------|-----------------------|----------|----------|-----------|
| 预训练         | pretrain_hq.jsonl     | 1.6GB    | 1        | 30分钟    |
| 监督微调(SFT)  | sft_mini_512.jsonl    | 1.2GB    | 2        | 80分钟    |
| 直接偏好优化(DPO)| dpo.jsonl            | 55MB     | 1        | 15分钟    |
| 强化学习(PPO/GRPO/SPO)| rlaif-mini.jsonl    | 1MB      | 1        | >400分钟  |
| LoRA微调       | lora_identity.jsonl/lora_medical.jsonl  | 22.8KB/ 34MB   | 1        | 10分钟内  |
| 推理优化       | r1_mix_1024.jsonl     | 340MB    | 1        | 10分钟内  |

### 模型测试
确保待测试的模型权重文件（`*.pth`）位于 `./out/` 目录下，执行以下命令启动测试：
```bash
# 示例：测试SFT微调后的模型
python eval_llm.py --weight full_sft
```

#### 测试参数说明
<details>
<summary>点击展开参数详情</summary>

| 参数名          | 说明                                                                 | 默认值     |
|-----------------|----------------------------------------------------------------------|------------|
| `--weight`      | 指定权重名称前缀（可选：pretrain/full_sft/dpo/reason/ppo_actor/grpo等） | -          |
| `--load_from`   | 模型加载路径（model=原生torch权重，其他路径=transformers格式）        | model      |
| `--save_dir`    | 模型权重目录                                                         | out        |
| `--lora_weight` | LoRA权重名称（None表示不使用）                                       | None       |
| `--historys`    | 历史对话轮数（需为偶数，0表示无历史）                                | 0          |
| `--max_new_tokens` | 最大生成长度                                                       | 8192       |
| `--temperature` | 生成温度（值越高随机性越强）                                         | 0.85       |
| `--top_p`       | nucleus采样阈值（控制生成多样性）                                     | 0.85       |

更多参数可直接查看 `eval_llm.py` 源码。
</details>

### 实验结果与模型评价
25.8M超小模型受限于参数量，测试阶段存在以下特性：
1. **知识偏移**：面对未训练过的领域问题时，易出现概念混淆（例如将LoRA微调原理回答为化学相关内容）；
2. **生成稳定性问题**：部分场景下会出现文本重复、逻辑崩溃（类似早期GPT-3的重复生成问题）；
3. **适用场景**：适合LLM原理学习、轻量化部署验证，不适合实际生产环境的复杂任务。

### 贡献指南
本项目基于官方MiniMind优化，诚挚欢迎开发者/学习者参与共建：
- 🐞 **提交Issues**：遇到代码问题、学习疑问或功能建议，可通过GitHub Issues发起讨论；
- ✨ **提交PR**：代码优化、注释补充、学习笔记完善等改进，均可提交Pull Request；
- 📣 **分享传播**：若本项目帮助你入门LLM，欢迎分享给更多学习者，推动AI社区普及。

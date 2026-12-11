# 四卡 TP2×CP2 监督微调

`configs/exp/3DHarnessBench/sft-view_interaction_mix-27b.yaml` 使用
`distributed.strategy: model_parallel`、TP2、CP2、DP1。四个进程共同处理同一条样本，
不再同时启用 FSDP。其他实验仍可沿用原有 single、DDP 或 FSDP 路径。

在目标四卡服务器的项目根目录执行：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
PYTORCH_ALLOC_CONF=expandable_segments:True \
OMP_NUM_THREADS=4 \
pixi run python -m torch.distributed.run \
  --standalone --nnodes=1 --nproc-per-node=4 \
  -m harness_training.cli.training train \
  --config configs/exp/3DHarnessBench/sft-view_interaction_mix-27b.yaml \
  tracking.project=huggingface
```

W&B 实体可用 `tracking.entity=你的实体名称` 显式覆盖。只检查架构、内核和进程数量时，
把 `train` 改为 `check-runtime`；该检查不加载模型权重，也不验证峰值显存。
重复原训练命令会选择当前运行最近保存完整的检查点，并恢复模型、优化器、调度器、
随机状态及采样位置。已经完成的运行直接返回已保存指标。

## 数据和 loss mask

四个场景均从 `data/trajectory_cleaned_v3` 读取，共 100 个对象、1,000 条样本。
按对象划分为 990 条训练、10 条验证，同一对象跨场景归属一致。每行的
`target_indices` 指定计入损失的 assistant 消息，其他 token 标签为 -100。
Single-view 和 Multi-view 的四行独立对话保持独立；交互场景每个文件一行完整轨迹。

训练顺序由 `train_sampling_strategy: random`、`data_seed: 42` 控制，每轮重新生成相同的
四进程共享随机顺序，消息内部顺序不变。每卡微批量为 1，累积 32 条样本再更新一次。
DP 为 1，有效批量为 32，而不是 128。累积窗口按实际监督 token 总数归一化；
CP 只汇总各序列分片的监督数量，不把 TP 的重复副本计入分母。

模型先按完整图片顺序生成嵌入和多模态位置，再切分序列。标签在切分前完成因果偏移，
因此跨 CP 边界的预测不会丢失。长度为奇数时只在全局尾部补齐一个 mask 位置。
没有监督 token 的 CP 分片仍参与注意力通信和反向传播。mask 不会切断上下文的计算图。

## 模型与训练状态

Qwen3.5 解码器矩阵和输出头词表权重按 TP 分片，CP 分片保留序列的连续区间。
TP 组内投影输出仍然复制，视觉模块和输入嵌入冻结并复制，因此不能把全部显存简单除以四。
全注意力使用分块 FlashAttention 通信，线性注意力使用 FLA 原生 CP 卷积与递归状态通信。
CUDA 路径不回退到二次方显存的数学注意力；CPU 数学实现仅用于小规模数值验证。

冻结解码器矩阵使用 NF4 四位量化，计算及激活为 BF16。LoRA 参数、梯度和 AdamW 状态
保持 FP32；输出头冻结权重保持 FP32，投影使用自动混合精度，随后以 FP32 计算 logits 和损失。
分块损失、MLP 分块、视觉微批量及分组激活检查点均沿用 YAML 中的显式参数。

当前路径支持 DP1 的 Qwen3.5 LoRA、torch AdamW、按步或按轮验证与保存，以及 W&B 记录。
配置若请求 FSDP/DeepSpeed 混用、额外数据并行、完整微调、可执行性评估或最佳模型选择，
会在加载权重前明确报错，不会自动切换并行方式。

检查点包括标准 `adapter_model.safetensors`、`adapter_config.json`，各进程的优化器和随机状态，
调度器、训练进度、数据签名，以及所有文件写入后才生成的完成标记。缺少任一进程状态的
检查点不会用于恢复。数据或 target mask 变化时拒绝从原检查点继续。最终 adapter 可由原有
`model.init_from` 和服务入口读取；以 adapter 开启新训练不继承旧优化器或步数。

## 验证范围

已用四进程 CPU 小 Qwen 验证带图输入、奇数长度、空监督 CP 分片，以及损失和 LoRA 梯度
与单进程参考的一致性；还检查了真实训练入口的更新、验证、检查点保存、自动恢复和
标准 adapter 重新加载。恢复后的最终权重与连续训练逐元素一致。

CPU 数值测试使用全注意力小模型；真实模型还包含需要目标 GPU 验证的 FLA 线性注意力 CP 内核。
这些检查不代表完整 27B 模型或四张 H100 上的显存测试已经通过。目标服务器可以先执行
`bash temp/run_longest_h100.sh`，测试当前最长的 131,343 token 样本直到反向传播和优化器更新。
该脚本与正式训练复用同一个 `ParallelQwenModel`，但不执行完整训练的保存恢复流程。

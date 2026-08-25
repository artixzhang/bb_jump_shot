首先, 我们使用的是一种基于当前的 step index 给出参考动作 $q_{ref}$ 并叠加 Residual Policy 输出的动作 $\alpha \cdot a$ 的方案.
我们要完成一个动作轨迹加载模块, 我们有投篮动作帧序列, 还有两个标准动作: stand, hold. 加载了投篮动作轨迹后, 我们需要为 obs 的 buffer 计算标准速度数据, 由于我们要给出历史 3 帧, 因此我们把第一帧的速度数据复制 3 份作为历史数据. 如果是动作切换的话, 又系统自动进行平滑插值计算, 算出过渡轨迹中的各个 $q_{ref}$. 由于这不是一开始就会出现的情况, 所以关节速度是不需要计算的. 如果一开始就随机到 stand 或者 hold 的话, 那么历史速度直接给 全零 就好.
然后机器人在一个 episode_length_s 中以随机状态开始, 在一个任务结束后, 自动切换到另外一个随机任务. 切换任务不是随机状态开始, 而是过渡. 要注意的是, 一旦切换到 hold 的时候, 篮球的位置一定要重置, 保证机器人能拿到篮球. 只有 hold 任务可以切换到 shoot, 因为投篮前手里必须有篮球.
然后是我们的 Reward design: 
$$r_t = r_t^b \cdot r_t^o \cdot r_t^{rel} \cdot r_t^{reg} \cdot r_t^{cg}$$
其中:
- Body Kinematics Reward $r_t^b$ 包括humanoid position reward, rotation reward, position velocity reward, and angular velocity reward.
- Object Kinematics Reward $r_t^o$ 包括object position reward, rotation reward, position velocity reward, and angular velocity reward.
- Relative Motion Reward $r_t^{rel}$ 手和球的相对位置.
- Velocity Regularization $r_t^{reg}$ 正则化项.
- Contact Graph Reward $r_t^{cg}$ 只考虑手和球的接触.

所有项都必须是正项, 使用高斯核函数, 单步满分是1.0

**所有的 Reward 项（包括正则化项）全部通过高斯指数函数映射到 $(0, 1]$ 区间**

$$\text{Term} = \exp(-k \cdot \text{Error}^2) \in (0, 1]$$

* **绝对没有负数**：
  * 在传统 RL 中，惩罚通常写成负数加法（比如 $-0.02 \times \|\Delta a\|^2$）；
  * 但在全乘法体系中，**正则化项 $r_t^{reg}$ 也写成指数形式**：
    $$r_t^{reg} = \exp\left( -k_{a} \|\Delta a\|^2 \right) \cdot \exp\left( -k_{\tau} \|\tau\|^2 \right) \in (0, 1]$$
    * 动作越平滑、力矩越小，项越接近 $1.0$；
    * 动作剧烈抖动，项衰减接近 $0.0$，从而将总奖励拉低。
* **完美状态**：所有项都是 $1.0 \implies 1.0 \times 1.0 \times 1.0 \times 1.0 \times 1.0 = 1.0$（单步满分）。
* **一票否决**：只要有任何一项搞砸（比如球掉了，或者没跳），那一项趋近于 $0$，整个 step 的奖励瞬间归零

$r_t^{rel}$（相对运动奖励）的具体物理含义

* $r_t^b$：身体各关节相对世界坐标系是否对齐 [2]。
* $r_t^o$：篮球相对世界坐标系的位置、速度是否对齐 [2]。
* **$r_t^{rel}$（极关键）**：**手掌相对篮球的局部相对位置/旋转误差** [2]：
  $$r_t^{rel} = \exp\left( -k_{rel} \cdot \| (p_{\text{hand}} - p_{\text{ball}}) - (p_{\text{hand}}^{\text{ref}} - p_{\text{ball}}^{\text{ref}}) \|^2 \right)$$
  * **作用**：即使整个机器人起跳位置稍微偏了 $5\text{cm}$，只要手掌依然精准贴在篮球的相应部位，$r_t^{rel}$ 依然能给高分，**强力指导手掌如何控球**。

1. **控制**：`ResidualJointPositionAction`（$q_{\text{ref}} + \alpha a$）
2. **轨迹与状态机**：`JumpShotCommand`（管理 `hold`/`shoot`/`stand` 循环、在线 Smoothstep 插值、RSI 历史回填、篮球重置触发）
3. **奖励**：SkillMimic 全乘法核函数（$r_t^b \cdot r_t^o \cdot r_t^{rel} \cdot r_t^{reg} \cdot r_t^{cg}$）[2]
4. **观测**：轻量化误差观测 + 历史 3 帧 + 前瞻 2 帧 + 任务目标

对于每个动作切片, 在加载数据时, 应该补充计算:
- 关节角速度 (通过中心差分), 并用首帧补充buffer, 用于observation.
- link pos, rot

在动作切换时, 只做关节级跟踪和根节点跟踪, 不考虑link级的fk奖励, 保证过渡逻辑的轻量

维护状态变量:
- cmd: 当前指令
- is_transitioning: 标记过渡状态
- trans_step: 记录过渡步数
- tau_clip: 动作进度百分比, 当超出最后一帧时裁切百分比到 1.0.

系统重置永远不会随机到过渡状态, 过渡状态只会在rollout过程中触发.

设距离最近的接触帧的时间差为 $\Delta t_{\text{contact}}$（秒）：

$$
w_t^{rel} = \begin{cases}
1.0, & \text{当前帧处于接触状态 } (c_t = 1) \\
\exp\left(-\frac{(\Delta t_{\text{contact}})^2}{2\sigma^2}\right), & \text{脱手但处于近接窗（如出手后 0.08s 内）} \\
0.0, & \text{完全脱离接触状态}
\end{cases}
$$

**CommandManager**是统一的目标发生器.
1. 记录环境状态
2. 动作状态转移
3. 平滑插值
4. 提供数据接口
5. 参考状态更新

在普通任务中, 目标是简单的一个静态向量, 速度指令. 但在Mimic任务中, 目标本身是复杂, 随时间流动的多动作轨迹.

为了在每个时刻给神经网络提供当前的目标, 必须维护`状态记录`, `状态转移`, `平滑插值`. 本质上都是同样的目的: 此刻的目标参考值.
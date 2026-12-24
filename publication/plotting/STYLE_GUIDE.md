# 正式绘图代码规范

基准实现：`fig02_accuracy_efficiency.py`（原 `figure_panel45_cases.py`）。
以后新增或修改论文图按此结构组织；不要为了统一风格改写既有实验定义。
本规范替代早期“所有绘图代码完全平铺、不做封装”的约定。

## 1. 文件与结构

- 一张正文主图一个入口：`figNN_<scientific_topic>.py`，名称表达内容，
  不使用 `new`、`final2`、`optimized` 作为代码版本管理。
- 文件头说明科学问题、子图 A/B/C 的含义、队列和主要预处理。
- 顺序统一为：项目路径/导入 → Configuration → 小型工具 → 数据读取与
  校验 → 各子图函数 → 最终 GridSpec 布局 → `main()`。
- 函数按单一职责命名，如 `load_main_inputs`、`build_overview`、
  `plot_accuracy_efficiency`、`plot_spectrum_panel`、`create_final_figure`。
  数据通过参数传递；不引入图形工厂、继承体系或无必要的通用封装。
- `if __name__ == '__main__': main()`；导入模块不得读取大型数据、推理
  或保存图片。新的绘图入口应将字体/rcParams 等全局设置也放在运行阶段。
- 路径以 `Path(__file__)` 定位仓库，不硬编码用户名、机器目录或依赖 cwd。

## 2. 配置与可复现性

- 顶部集中声明输入/输出、模型/方法顺序、颜色、marker、样例 ID、
  字体字号、figsize、DPI、bootstrap seed 和次数。
- 方法的名称、排序、颜色和符号使用命名映射，不分别维护易错位的 tick。
- 通用样式优先复用 `style.py`，该图的有意覆盖集中且只设置一次。
- 保留作者最新布局；需要变更科学口径时明确说明，不在排版任务中偷换模型。
- 使用明确的 checkpoint 和数据来源，不能默认最新文件就是应报告的实验。

## 3. 数据与统计

- 实验输出只读；生成的 PNG 和小型审计 CSV 写入 `publication/generated/`。
- 在绘图前检查样本 ID 唯一性、配对完整性、样本量、有效 mask 和有限值。
- 必须记录不同队列、失败/QC 排除、CPU/GPU、计时范围与平滑/缩放协议。
- 不补造缺失时延，不把部分成功轨迹当作完整队列，不混用全测试集和 45 分子。
- 指标由实际预测数组或可追踪的逐样本 CSV 得到；保存汇总与样例选择记录。
- 区分均值、分位数、bootstrap CI 和标准差。样例择优、测试后调参应明示。
- Cosine 与 Pearson r 默认使用小数，谱图标签保留三位；差值轴也使用
  原始小数差值，除非明确标作百分点。格式变化不改变存储的原始数值。
  正文及 SI 的 cosine 绝对值保留三位小数，Fig. 2C/D 的 Pearson 标签同样
  保留三位；Top-1 和 Recall 使用两位小数的百分数。显示格式不改变原始数据
  或点位；很小的差值、标准差、技术阈值及物理属性误差保留必要精度。

## 4. 视觉约定

- 用 GridSpec 统一边界与列宽；共享频率范围、谱图高度、线宽和指标位置。
- 多方法散点：同一方法跨图同色，不同方法使用不同 marker；直接标签优先。
  必须引导线才能辨识时才添加；不要为避免重叠移动真实数据点。
- 分类轮廓是视觉分组而非置信区间。对数轴先变换至轴坐标再拟合轮廓。
  HARMONY 单点不用额外类别圈。
- 方法名与分类名在网格/曲线附近使用白底、无边框、小 padding，保持可读。
- 光谱：实验为浅灰填充，预测为方法色实线；归一化基于共同有效全谱范围。
  不为局部放大重新归一化，不让内嵌结构遮挡谱峰。
- 正文 Fig. 2–5 使用 `style.py` 的 `create_panel_grid(nrows, ncols)`。
  默认单元为 7.8 × 6.3 inch，其中坐标轴为 5.3 × 4.4 inch；
  可按内容通过 `row_heights`、`row_gap` 调整行高/间距，或让一个子图跨列。
  Fig. 2/3 使用三行两列布局：性能、无编号分子结构、谱图；Fig. 3A 跨首行。
  不再强制所有轴等尺寸；分子结构行隐藏坐标轴且不占用子图编号。
  当前 Fig. 2 为间距基准：Fig. 2–5 统一 `gs.update(wspace=0.15)`，
  保留画布宽度和外边距。Fig. 2/3 用五行网格承载三行内容，
  `row_heights=[4.5, 1, 1.5, 0.3, 6]`、`row_gap=0`，第 1/3 行留空。
  Fig. 4/5 两行轴高均为 4.5 inch，行间距分别为 1.7/2.0 inch，
  为旋转模型名和多行阶段名预留空间，避免被下一行坐标轴遮挡。
  保持列宽和字号一致。不要使用 `tight_layout` 或 `constrained_layout`
  改变子图布局。按作者最新要求，`save_main_figure` 在完成画布检查后，
  仅收紧外围留白：使用包含轴标题、刻度、图例和注释的显式边界，
  外加 0.06 inch 安全边距；PNG/PDF 使用同一个边界，不独立自动裁切。
  内部轴尺寸、字号和行列间距不变；导出尺寸与正文等宽缩放后的有效字号
  记录在样式审计中。传入 `outer_pad_inches=None` 可保留完整工作画布。
- 用 `apply_main_figure_style` 设置固定字号；字号不随行列数改变。
  两列图在正文 5.15 inch 显示宽度下，轴标题 7.5 pt、刻度/图例/注释
  6.2 pt、数值 5.8 pt、子图角标 10 pt。轴标题、刻度、数值分别设字号，
  不强制对齐不同子图的纵轴标题，使用 Matplotlib 自动间距及短 labelpad。
  单路径轨迹（如 Fig. 5A）的节点名称优先放在横轴 tick 上；多分支轨迹
  （如 Fig. 3A）使用节点旁直接标签；保留横轴底线，不显示刻度、刻度文字
  或横轴标题，省略重复图例。
- 正文仅使用 `style.py` 的 `MAIN_PALETTE`：蓝、绿、红、橙、灰五色，
  另加实验填充、网格和文字的中性色。不要为单张主图增加局部色板。
  HARMONY/HarmoNet 红、SpecGNN/Chemprop-IR/graph 绿、DFT/IR 蓝、Raman 橙、
  baseline/Grad 灰。Pseudo 复用蓝色，agent 复用橙色。
  Fig. 4 的属性预测比较使用 Grad 金黄、Direct 蓝，不使用红色；A 使用
  alpha=0.16 的浅色填充和同色边框，B 使用对应的不透明深色折线；
  D 的 IR/Raman 对比仍按模态着色。Fig. 5A 用细连线而不是箭头连接步骤。
  Fig. 3B 与 A 的对应输入分支保持一致：无 graph 为蓝，无 harmonic 为绿，
  无 metadata 为深金黄，完整模型为红。扩池与非扩池用同色及不同填充区分。
  当 IR/Raman 是比较维度时按模态着色；否则同一方法保持同色。
  Fig. 3C 按作者指定采用浅蓝/浅绿/浅金黄三色，分别表示 w/o graph、
  w/o harmonic、w/o metadata；复用共享蓝/绿/橙色，填充 alpha=0.16，
  同色实线边框、深灰误差线，与 Fig. 2B 的低饱和填充一致。
  Fig. 3C 的波数区间刻度上下限之间保留一行空白，中央用矢量短竖线连接
  （长度为刻度字号的 0.28 倍，线宽 0.8 pt），不使用 `|` 字符；
  图例使用 `w/o\n分支名`；刻度
  和图例分别采用共享 `tick`、`legend` 字号，不再局部缩小字体。
  以 Fig. 2B 的 `METHOD_COLORS` 为方法颜色的唯一来源。Fig. 5C 中
  baseline 灰、SpecGNN 绿、HARMONY 红；NIST/SDBS 改用圆/方 marker
  与实/虚线区分；Fig. 5B/D 的所有点（包括扩池点）均为实心，避免数据集颜色覆盖方法含义。
- 子图字母仅保留 A/B/C/D（六子图扩展至 E/F），统一置于轴内左上角，调用
  `add_panel_label(..., inside=True)`；不额外添加子图标题或全图标题。
  结构作为列标识时不额外分配子图字母。
- 正文图必须使用仓库 Arial 字体，缺字体时明确报错，不静默 fallback。
  `cm$^{-1}$` 使用 Arial 数学字体，不使用该字体缺失的 Unicode 上标负号。
  在论文实际尺寸下检查文字，而非只检查放大的 PNG。
  用 `save_main_figure` 导出；它记录实际轴尺寸，检查 Arial、轴内角标、画布裁切
  及图内注释/图例文字的包围盒重叠，
  并生成同名 `_style.json` 样式审计。

## 5. 输出、发布与归档

- 正文 Fig. 2–5 同时生成 PNG 预览和原生 PDF；通过 `save_main_figure(..., pdf_path=...)`
  将活跃 Matplotlib 图形直接导出到 `harmony-manuscript/figures/main/`，正文引用 PDF。
  PDF 嵌入 TrueType 字体；已有分子位图及显式 rasterized 的密集散点保持栅格内容。
  不通过 PNG 转换 PDF；其他图片默认仍为 PNG。关闭 figure、NPZ、LMDB 等资源。
- 运行入口：`python -m publication.plotting.fig02_accuracy_efficiency`。
- 图片生成与 LaTeX 同步分开：确认后复制到 `harmony-manuscript/figures/`，
  更新图注、正文引用、`tools/sync_evidence.py` 映射和证据哈希。
- 查看 PNG 并编译正文；检查字体、遮挡、分页、过大浮动图与失效引用。
- 正在使用的 SI 图入口放在 `publication/plotting/supplement/`，不要混在
  正文主图的执行流程中。Fig. 3 的 metadata、graph-token pooling 和
  crossed-input 图运行 `python -m publication.plotting.supplement.fig03_ablation`。
  400–2000 cm⁻¹ 重新训练的输入消融图运行
  `python -m publication.plotting.supplement.restricted_window_ablation`；
  单独读取已完成的受限波段评测，保存分子等权图示及按记录等权的审计汇总。
  主图和 SI 共用可导入的读取/统计函数，不复制计算实现。
  Fig. 3A 与 SI 使用同一组 `results/fusion_ablation_sg14_3_v1` 结果，三输入终点为 `all_heavy`。仅查看未平滑结果时
  显式设 `FIG3_A_SG_RESULTS=raw`。SI 历史 raw/SG(19,4) 口径保持不变。
- 不再使用的历史/临时/SI 脚本进入有日期的 archive，记录原路径与新路径，
  修正迁移后的 root 定位和依赖；不删除实验数据或作者未提交的改动。
- 正文主图 PNG 统一放在 `publication/generated/` 根目录，使用
  `figNN_<scientific_topic>.png`。修改输出名称时同步更新生成器和证据
  映射；正文中的既有图片名称由独立的发布步骤维护。

Fig. 5 当前使用三行两列：保留 A–D，E 为 NIST 文献数值对照，F 为二肽 LT 和三肽 FYY 的 Raman 预测案例，使用 Full-ML SEAM epoch199 和 SG(14,3)，保存来源与指标审计；LT 和 FYY 为作者指定的展示案例。E 中本工作数值复用 C 图逐题统计，不硬编码。

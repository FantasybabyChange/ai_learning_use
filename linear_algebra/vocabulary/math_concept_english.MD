# 线性代数数学概念难词中英文对照表

**文档来源**：https://immersivemath.com/ila/ch00_preface/preface.html （前言及各章标题）  
**更新日期**：2026-08-18  
**说明**：收集 Immersive Linear Algebra 前言、弹窗术语解释及章节标题中的数学概念词汇，格式与 spring_ai_learning 的 concept_english.MD 一致：**英文原词 | 中文翻译 | 简单解释**。

## 1. 前言（Preface）中的数学相关词汇

- **linear algebra** | 线性代数 | 研究向量、矩阵和线性方程组的数学分支
- **interactive illustration** | 交互式插图 | 可以拖动、旋转操作的动态图示，本书核心特色
- **intuitive** | 直观的 | 凭直觉就能理解的，不需要严格推导
- **concrete example** | 具体例子 | 与抽象相对，实际可感知的实例
- **formal math** | 形式化数学 | 用严格定义、符号和定理表述的数学
- **generalize** | 推广、一般化 | 把特殊情形的结论扩展到更普遍的情形
- **abstract** | 抽象的 | 脱离具体实例，只保留本质结构
- **terminology** | 术语 | 某学科专用的词汇（书中以弹窗形式解释）
- **digest** | 消化、理解吸收 | 把知识理解并内化（非"摘要"义项）

## 2. 弹窗术语解释（Popup-help）中的数学词汇

- **system of equations** | 方程组 | 多个方程联立，求共同的解
- **linear** | 线性的 | 只含常数项和一次项，如 9x、-2y、0.5z，没有 x²、xy 等
- **polynomial terms** | 多项式项 | 由变量和系数相乘构成的式子中的各项
- **zeroth order** | 零次（阶） | 即常数项，不含变量
- **first order** | 一次（阶） | 变量的一次幂项，如 9x
- **constant** | 常数 | 固定不变的数值
- **matrix** | 矩阵 | 按行列排列的数字矩形阵列
- **minor** | 余子式 | 删去第 i 行第 j 列后剩下的 (n-1)×(n-1) 矩阵的行列式，记作 D_ij
- **determinant** | 行列式 | 方阵的一个标量属性，可判断可逆性、体积缩放倍数
- **row** | 行 | 矩阵中水平方向的一排元素
- **column** | 列 | 矩阵中竖直方向的一排元素
- **n × n matrix** | n 阶方阵 | 行数和列数相等的矩阵

## 3. 章节标题中的核心数学概念（Ch1-10）

- **vector** | 向量 | 既有大小又有方向的量，用坐标数组表示
- **scalar** | 标量 | 只有大小没有方向的纯数值，与向量相对
- **dot product** | 点积（数量积） | 两个向量运算得到一个标量，衡量方向相似程度
- **vector product** | 向量积（叉积） | 三维空间中两个向量运算得到一个新向量，垂直于原两向量
- **cross product** | 叉积 | vector product 的常用别名
- **Gaussian elimination** | 高斯消元法 | 通过行变换逐步消元求解线性方程组
- **rank** | 秩 | 矩阵中线性无关的行（或列）的最大数目，反映矩阵的"信息量"
- **linear mapping** | 线性映射 | 保持加法和数乘的变换，可用矩阵表示
- **linear transformation** | 线性变换 | 线性映射的同义词，强调空间的变换视角
- **eigenvalue** | 特征值 | 变换中特征向量被拉伸/压缩的倍数
- **eigenvector** | 特征向量 | 变换后方向不变（只被缩放）的向量

## 4. 第1章：引言（Introduction）

来源：https://immersivemath.com/ila/ch01_introduction/ch01.html

### 1.1 符号约定（Notation）

- **notation** | 符号约定、记号 | 数学中表达概念的书写规则
- **scalar** | 标量 | 只有大小的实数值，本书用小写字母表示（如 a, k, t）
- **real number** | 实数 | 有理数和无理数的全体，记作 ℝ
- **rational / irrational** | 有理的 / 无理的 | 能写成整数之比的数 / 不能的（如 π、√2）
- **subscript** | 下标 | 字母右下角的小标记，如 k₁ 中的 1，用于区分不同的数
- **summation** | 求和 | ∑ 符号表示的连加运算
- **absolute value** | 绝对值 | \|k\|，负数去掉负号，非负数不变
- **set** | 集合 | 一组对象的汇集，如 {1,2,4}
- **belongs to (∈)** | 属于 | k ∈ ℝ 表示 k 是实数集中的一员
- **interval** | 区间 | 数的取值范围，方括号含端点，圆括号不含端点
- **parenthesis** | 圆括号 | 区间中的软括号 ( )，标记端点不包含在内
- **endpoint** | 端点 | 区间的边界值

### 1.2 三角学（Trigonometry）

- **trigonometry** | 三角学 | 研究三角形边角关系的数学分支
- **cosine / sine / tangent** | 余弦 / 正弦 / 正切 | cos / sin / tan 三个基本三角函数
- **right triangle** | 直角三角形 | 含一个90度角的三角形
- **hypotenuse** | 斜边 | 直角三角形中最长的边（直角的对边）
- **Pythagorean theorem** | 勾股定理 | 直角三角形中 c² = a² + b²
- **trigonometric identity** | 三角恒等式 | 对任意角都成立的三角等式
- **trigonometric unity** | 三角基本恒等式 | cos²θ + sin²θ = 1
- **law of cosines** | 余弦定理 | c² = a² + b² − 2ab·cos γ，勾股定理的推广，推导向量点积的关键
- **law of sines** | 正弦定理 | sin α/a = sin β/b = sin γ/c
- **inverse function** | 反函数 | 原函数的"逆运算"，如 arcsin 是 sin 在限定范围内的反函数
- **arcsin / arccos** | 反正弦 / 反余弦 | 值域分别为 [-π/2, π/2] 和 [0, π]
- **range** | 值域；取值范围 | 函数输出值的集合；也用于表示区间范围
- **image** | 像 | 映射 F 的值域，即所有 F(x) 组成的集合
- **mapping** | 映射 | 从一个集合到另一个集合的对应规则
- **omit** | 省略、略去 | 书中"omit the proofs"即略去证明
- **recap** | 回顾、复习 | 对已学知识的简要重述

## 5. 学习建议

1. 重点记忆 **minor**（余子式）与 **determinant**（行列式）的区别：前者是删行删列后的行列式，后者是原方阵的属性
2. **vector product** 和 **cross product** 是同一概念，教材用词不同，阅读时注意
3. **linear mapping** 与 **linear transformation** 同义，Strang 教材偏好后者
4. eigen- 前缀源自德语"固有的、自身的"，eigenvalue/eigenvector 即矩阵"自身固有的"值与向量
5. **range** 一词多义：区间语境是"取值范围"，映射语境是"值域"（与 image 同义），注意区分
6. **arcsin 陷阱**：sin θ = a 有无穷多解（θ = arcsin(a) ± 2kπ），arcsin 只返回主值范围内的一个解

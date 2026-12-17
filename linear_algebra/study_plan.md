# 线性代数快速学习计划：针对AI大模型

本计划旨在帮助你在4周内快速复习线性代数，重点学习AI大模型中常用的部分。

## 总体目标

- 掌握线性代数的核心概念和运算
- 理解这些概念在AI大模型中的应用
- 能够使用Python实现常见的线性代数运算
- 为后续学习深度学习和大模型打下坚实基础

## 教材方案：主教材 + 补缺

主教材：[Immersive Linear Algebra](https://immersivemath.com/ila/learnmore.html)（在线交互式教材，英文，共10章，需浏览器支持 WebGL）

- 第1-2周以它为主：Ch2-8 覆盖向量/点积/矩阵/高斯消元/秩，Ch9-10 覆盖线性变换/特征值，交互式图示利于建立几何直觉
- 配合 3Blue1Brown《线性代数的本质》视频（B站有中文字幕，15集约3小时）
- 覆盖缺口：书中无 SVD/QR/Cholesky/PCA（更新停在2020年），第3周改用 MIT 18.06（Gilbert Strang）SVD 相关几讲（Lecture 29-30）或《Mathematics for Machine Learning》第4章（免费 PDF：mml-book.github.io）补齐

## 第一周：基础概念

### 学习内容
1. **向量和矩阵基础**
   - 向量的表示、加法、点积、范数
   - 矩阵的表示、加法、乘法、转置
   - 特殊矩阵：单位矩阵、对角矩阵、对称矩阵

2. **线性方程组**
   - 高斯消元法
   - 矩阵的秩和线性相关性

### 实践任务
- 完成`exercises/exercise1_vector_operations.py`
- 完成`exercises/exercise2_matrix_operations.py`
- 在`basics/`目录中运行示例代码

### 学习资源
- 主教材：Immersive Linear Algebra Ch2-8（向量/点积/叉积/高斯消元/矩阵/行列式/秩）
- 阅读`basics/README.md`
- 运行`basics/vectors_and_matrices.py`

## 第二周：向量空间与线性变换

### 学习内容
1. **向量空间**
   - 线性无关、基、维数
   - 子空间

2. **线性变换**
   - 线性变换的矩阵表示
   - 特征值和特征向量
   - 主成分分析（PCA）

### 实践任务
- 完成`exercises/exercise3_special_matrices.py`
- 完成`exercises/exercise4_eigenvalues.py`
- 在`decompositions/eigen_decomposition.py`中学习PCA

### 学习资源
- 主教材：Immersive Linear Algebra Ch9-10（线性映射/特征值与特征向量）
- PCA 书中未覆盖，参考 MML 第5章或本目录`decompositions/eigen_decomposition.py`
- 阅读`decompositions/README.md`
- 运行`decompositions/eigen_decomposition.py`

## 第三周：矩阵分解

### 学习内容
1. **特征分解**
   - 对角化
   - 对称矩阵的特征分解

2. **奇异值分解（SVD）**
   - SVD的定义和性质
   - SVD在降维和推荐系统中的应用

3. **其他分解**
   - QR分解
   - Cholesky分解

### 实践任务
- 完成`exercises/exercise5_svd.py`
- 完成`exercises/exercise6_pca.py`
- 在`decompositions/`目录中运行所有示例

### 学习资源
- 补缺教材：MIT 18.06 Lecture 29-30（SVD）或 MML 第4章（主教材未覆盖矩阵分解）
- 运行`decompositions/svd.py`
- 运行`decompositions/qr_decomposition.py`
- 运行`decompositions/cholesky_decomposition.py`

## 第四周：AI大模型中的应用

### 学习内容
1. **神经网络中的线性代数**
   - 前向传播中的矩阵乘法
   - 反向传播中的梯度计算

2. **注意力机制**
   - 自注意力机制
   - 多头注意力机制

3. **优化算法**
   - 梯度下降中的向量运算
   - Adam优化器

### 实践任务
- 完成`exercises/exercise7_neural_network.py`
- 完成`exercises/exercise8_attention.py`
- 完成`exercises/exercise9_recommendation_system.py`
- 在`applications/`目录中运行所有示例

### 学习资源
- 运行`applications/neural_network_forward.py`
- 运行`applications/attention_mechanism.py`

## 每日学习建议

1. **理论学习**（30分钟）
   - 阅读相关概念和公式
   - 理解数学原理

2. **代码实践**（60分钟）
   - 运行示例代码
   - 完成练习
   - 修改参数观察结果

3. **应用思考**（30分钟）
   - 思考这些概念如何应用于AI大模型
   - 尝试用线性代数解释神经网络中的操作

## 学习检查点

### 第一周结束
- [x] 理解向量的定义、表示方式（行向量 / 列向量）
- [x] 掌握向量加法、标量乘法、点积、叉积的计算与几何意义
- [x] 理解 L1 / L2 / 无穷范数的含义与计算
- [x] 掌握向量归一化与单位向量
- [x] 理解余弦相似度 = 归一化后的点积
- [x] 理解向量正交的定义与判断条件
- [x] 理解点积在 Attention 机制中的作用
- [ ] 能够熟练进行矩阵运算（矩阵加法、乘法、转置、逆）
- [ ] 能够判断矩阵的可逆性

### 第二周结束
- [ ] 理解特征值和特征向量的含义
- [ ] 能够实现简单的PCA算法
- [ ] 理解线性变换的矩阵表示

### 第三周结束
- [ ] 掌握SVD的计算和应用
- [ ] 理解QR分解和Cholesky分解的用途
- [ ] 能够使用矩阵分解解决实际问题

### 第四周结束
- [ ] 理解神经网络中的矩阵运算
- [ ] 能够解释注意力机制的计算过程
- [ ] 能够用线性代数语言描述AI大模型中的操作

## 进阶学习

完成本计划后，建议继续学习：

1. **张量运算**：学习高阶张量的运算和深度学习框架中的张量操作
2. **数值优化**：学习更高级的优化算法和数值方法
3. **概率图模型**：学习概率论中的线性代数应用
4. **大规模矩阵计算**：学习分布式矩阵计算和GPU加速

## 常见问题解答

### Q: 为什么要在AI大模型中学习线性代数？
A: 因为AI大模型的核心是神经网络，而神经网络的所有计算本质上都是矩阵和向量运算。理解线性代数能帮助你更好地理解模型的工作原理。

### Q: 我应该花多少时间学习线性代数？
A: 建议至少4周的集中学习，每天2小时。之后可以在学习深度学习的过程中持续复习和应用。

### Q: 如何将线性代数知识应用到实际项目中？
A: 从实现简单的神经网络开始，然后尝试实现注意力机制，最后尝试优化模型参数。每一步都会用到线性代数知识。

### Q: 有哪些常见的误区需要避免？
A: 不要只记忆公式，要理解几何意义；不要只关注理论，要多实践代码；不要孤立学习，要联系AI应用。

## 学习成果评估

完成本计划后，你应该能够：

1. 独立完成线性代数相关的编程练习
2. 用Python实现常见的矩阵运算和分解
3. 理解AI大模型中的核心数学原理
4. 为后续学习深度学习和大模型打下坚实基础

记住，学习线性代数是一个持续的过程，不要急于求成。重点是理解概念，多实践，多思考如何应用到AI领域中。
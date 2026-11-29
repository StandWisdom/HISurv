# HISurv 源码整理

这是本地主方法源码包。服务器二轮实验脚本和本项目方法源码供内部审阅。

| 目录 | 源码 |
|---|---|
| 01_patch_extraction | WSI 组织筛选、补丁与坐标提取 |
| 02_feature_extraction | UNI/常规特征提取和 HIPT LV1 特征提取 |
| 03_aggregation | 自监督 Transformer 聚合器训练、HIPT LV2 区域聚合 |
| 04_superpatch_graph | 二轮 TCGA 实验使用的局部聚类与扩边构图入口 |
| 05_train_val_test | 患者级划分、内层验证选模、独立测试与生存指标 |
| shared | 图块与特征共用工具、HIPT 编码器定义、超补丁生成函数 |

运行前准备各入口的 YAML 或协议文件，并按需提供数据、已授权权重和 Python 依赖。常规 UNI 路径使用配置里的 uni_model_path（其中放 pytorch_model.bin）。HIPT LV1/LV2 分别使用 ckpt_path_lvl1、ckpt_path_lvl2。聚合器权重可由 03_aggregation 训练生成或由调用者提供。

在 Linux 中进入本包根目录，为预处理、聚合和构图进程设置以下路径。各入口的 --help 会显示其参数。

    export PYTHONPATH="$PWD/shared:$PWD/03_aggregation"
    python 02_feature_extraction/b_extract_features_lvl1.py --yml_opt_path /path/to/lv1.yml

HIPT LV2 和超补丁构图入口也接受显式 YAML 路径。训练测试独立运行，使用 survival_train_test.py 的 --backend 指定项目生存模型后端，--graphs 指定相应阶段的图目录。生存模型后端和实际实验配置仍在服务器。05_train_val_test/server_reference/ 保留二轮原始入口，用于核对实际运行口径，其中含服务器路径引用。

MANIFEST.tsv 按文件记录来源、是否适配以及 SHA-256。目录拆分后的适配限于共用导入、配置文件定位和本地编码器权重入口。归档内只含源码、说明和源码清单。

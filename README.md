# LifeLearning

> 📖 **在线阅读**：<https://h-jett.github.io/LifeLearning/>

按书架选择读物。每本书都有独立的章节导航、练习和搜索。

## 走走停停

| 书 | 主题 | 在线阅读 | 目录 |
|---|---|---|---|
| **系统学茶** | 工艺原理 + 茶叶化学 + 感官审评，对标评茶员知识体系 | [/tea/](https://h-jett.github.io/LifeLearning/tea/) | [`books/tea`](books/tea) |
| **珠宝入门** | 选购避坑 + 系统宝石学，对标准 GIA / FGA 知识框架 | [/jewelry/](https://h-jett.github.io/LifeLearning/jewelry/) | [`books/jewelry`](books/jewelry) |
| **系统学咖啡** | 风味化学 + 处理法与烘焙 + 萃取原理 + 杯测感官，对标 SCA / Q-Grader | [/coffee/](https://h-jett.github.io/LifeLearning/coffee/) | [`books/coffee`](books/coffee) |
| **系统品酒** | 品种产区 + 酿造陈年 + 系统品鉴，对标 WSET 框架 | [/wine/](https://h-jett.github.io/LifeLearning/wine/) | [`books/wine`](books/wine) |
| **做菜的原理** | 热、水、味、时间四条线：每一步操作、每一味调料、每个顺序为什么 | [/cooking/](https://h-jett.github.io/LifeLearning/cooking/) | [`books/cooking`](books/cooking) |
| **烘焙的原理** | 原料的七个角色 + 膨发三条路线 + 烘焙百分比：看懂配方，进而自己改配方 | [/baking/](https://h-jett.github.io/LifeLearning/baking/) | [`books/baking`](books/baking) |
| **系统学缠论** | 定义链条（分型→笔→线段→中枢→背驰→买卖点）与可检验判据；不荐股、不预测 | [/chanlun/](https://h-jett.github.io/LifeLearning/chanlun/) | [`books/chanlun`](books/chanlun) |

## AGI 技术

| 书 | 主题 | 在线阅读 | 目录 |
|---|---|---|---|
| **算法工程师的 Infra 入门** | 推理 → GPU 算子 → 框架 → 分布式训练，配 RTX 5090 真机实验 | [/infra/](https://h-jett.github.io/LifeLearning/infra/) | [`books/infra`](books/infra) |
| **多模态入门** | 从纯文本 LLM 出发，给 LLM 工程师的多模态一本书 | [/multimodal/](https://h-jett.github.io/LifeLearning/multimodal/) | [`books/multimodal`](books/multimodal) |
| **强化学习：从基础到 LLM 后训练** | 从 MDP、策略梯度讲到 RLHF/PPO/GRPO，配实际学习和机制实验 | [/rl/](https://h-jett.github.io/LifeLearning/rl/) | [`books/rl`](books/rl) |


## 共同的写法

- **教学法**：概念 → 思考题 → 实操（生活书提供实操方案，技术书配代码练习和实验输出）；思考题答案单独成册。
- **正确性纪律**：数值必须有出处；流传的说法逐条标注**证据强度**（✅ 有共识 / ⚠️ 有争议 / ❌ 明确错误）；
  查不到一手来源的**宁可不写**。
- **可移植 Markdown**：在 GitHub / 任意 Markdown 阅读器 / MkDocs 三边都能读。

## 仓库结构

```
books.yml                  # 单一真源：有哪些书、站点地址
scripts/build_site.py      # 逐本校验 + mkdocs build → site/<slug>/，再生成索引页
books/<slug>/              # 一本书 = 一个完整的 MkDocs 工程
  mkdocs.yml  docs/  CLAUDE.md  scripts/  README.md
.github/workflows/pages.yml
```

**各书之间完全隔离**：各自的 `mkdocs.yml`、主题、搜索索引、校验脚本、`CLAUDE.md`。
构建脚本只负责按 `books.yml` 逐本调用，不碰书的内部。

## 本地构建

```bash
pip install -r requirements.txt

python scripts/build_site.py                # 全部书（含各书自己的校验）
python scripts/build_site.py --only tea     # 只构建一本
python scripts/build_site.py --check        # 只跑校验不构建
```

产物在 `site/`：`site/index.html` 是书架索引，`site/<slug>/` 是各本书。

单独调试某一本时，进到书目录直接用 mkdocs 即可（`site_url` 会回落到 localhost）：

```bash
cd books/tea && mkdocs serve
```

## 加一本新书

1. `books/<slug>/` 建一个完整的 MkDocs 工程（可照抄现有任意一本的骨架）；
2. `mkdocs.yml` 里 `site_url` 写成 `!ENV [BOOK_SITE_URL, "http://127.0.0.1:8000/"]`，
   `edit_uri` 写成 `edit/main/books/<slug>/docs/`；
3. 在 `books.yml` 加一条记录（填写所属书架 `shelf` 和该书自己的校验命令）。

索引页会自动出现新卡片，不用手工维护列表。

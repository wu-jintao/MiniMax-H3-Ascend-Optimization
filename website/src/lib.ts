export const base = import.meta.env.BASE_URL.replace(/\/?$/, "/");
export const owner = "https://github.com/wu-jintao";
export const coauthor = "https://github.com/Thebearcoding";
export const repo = owner + "/MiniMax-H3-Ascend-Optimization";
export const pr = "https://github.com/vllm-project/vllm-omni/pull/12464";
export const proof = "c19119abd00e26bb20ae56e9b363f517af2451a6";
export const evidence = owner + "/vllm-omni/tree/" + proof;
export const contest = "https://competition.gitcode.com/competition/2128344276733841409/intro";
export const translate = (zh: boolean) => (en: string, cn: string) => (zh ? cn : en);

export interface HeroSlide {
  id: string;
  src: string;
  nameEn: string;
  nameZh: string;
  tagEn: string;
  tagZh: string;
  seed: number;
  meta: string;
}

export const heroSlides: HeroSlide[] = [
  {
    id: "zh4k-002",
    src: "gallery/zh4k-002-reef-1600.webp",
    nameEn: "Coral reef",
    nameZh: "水下珊瑚礁",
    tagEn: "4096 × 4096 · Real A3 PNG",
    tagZh: "4096 × 4096 · 昇腾 A3 真机直出",
    seed: 20276950,
    meta: "SHA e177393f · 6 steps · BF16",
  },
  {
    id: "zh4k-001",
    src: "gallery/zh4k-001-street-1600.webp",
    nameEn: "Rainy riverside street",
    nameZh: "雨后江城老街",
    tagEn: "4096 × 4096 · Real A3 PNG",
    tagZh: "4096 × 4096 · 昇腾 A3 真机直出",
    seed: 20269031,
    meta: "SHA b0f26996 · 6 steps · BF16",
  },
  {
    id: "holdout-001",
    src: "gallery/cmp-w22-03-opt.webp",
    nameEn: "Glass-dome library",
    nameZh: "玻璃穹顶图书馆",
    tagEn: "Wave 22 Compliant · 4K output",
    tagZh: "Wave 22 合规版 · 4K 输出",
    seed: 20270101,
    meta: "CLIP cos 0.9771 · 6 steps · BF16",
  },
  {
    id: "holdout-002",
    src: "gallery/cmp-w22-04-opt.webp",
    nameEn: "Winter street portrait",
    nameZh: "冬日围巾与小猫",
    tagEn: "Wave 22 Compliant · 4K output",
    tagZh: "Wave 22 合规版 · 4K 输出",
    seed: 20270102,
    meta: "CLIP cos 0.9943 · 6 steps · BF16",
  },
];

export interface EvolutionRow {
  id: string;
  labelEn: string;
  labelZh: string;
  noteEn: string;
  noteZh: string;
  seconds: number;
  speedupVsB8: string;
  rss?: string;
  badgeEn: string;
  badgeZh: string;
  highlight?: boolean;
}

export const compliantEvolution: EvolutionRow[] = [
  {
    id: "8c",
    labelEn: "8c initial baseline",
    labelZh: "8c 初始基线",
    noteEn: "Local 15 × 4K C=5 wall clock",
    noteZh: "本地 15 图 C=5 墙钟基线",
    seconds: 454.041,
    speedupVsB8: "0.65×",
    badgeEn: "Local",
    badgeZh: "本地实测",
  },
  {
    id: "b8-local",
    labelEn: "Stock B8 baseline",
    labelZh: "Stock B8 对照基线",
    noteEn: "8-tile batched VAE · RSS 30.71 GiB",
    noteZh: "8 块合批 VAE · RSS 30.71 GiB",
    seconds: 297.315,
    speedupVsB8: "1.00×",
    rss: "30.71 GiB",
    badgeEn: "Official 50.3816",
    badgeZh: "官方 50.3816",
  },
  {
    id: "wave18",
    labelEn: "Wave 18 compliant",
    labelZh: "Wave 18 严格合规",
    noteEn: "Live per-step TokenRefiner · official PASS",
    noteZh: "每步真实 TokenRefiner · 官方 PASS",
    seconds: 202.13,
    speedupVsB8: "1.47×",
    badgeEn: "Official 66.3116",
    badgeZh: "官方 66.3116",
    highlight: true,
  },
  {
    id: "wave22",
    labelEn: "Wave 22 SDMA_0AIV",
    labelZh: "Wave 22 SDMA_0AIV",
    noteEn: "HSDP + SDMA IPC + SHM ring · 2.24× vs 8c",
    noteZh: "HSDP + SDMA IPC + SHM 环 · 较 8c 2.24×",
    seconds: 202.734,
    speedupVsB8: "1.47×",
    rss: "21.23 GiB (−9.48)",
    badgeEn: "Local NPU 0",
    badgeZh: "本地 NPU 0",
    highlight: true,
  },
];

export interface CompareItem {
  id: string;
  seed: number;
  titleEn: string;
  titleZh: string;
  beforeSrc: string;
  afterSrc: string;
  prompt: string;
  metricsEn: { label: string; value: string; accent?: boolean }[];
  metricsZh: { label: string; value: string; accent?: boolean }[];
}

export interface CompareSuite {
  id: "wave22" | "pr12456";
  tabEn: string;
  tabZh: string;
  beforeLabelEn: string;
  beforeLabelZh: string;
  afterLabelEn: string;
  afterLabelZh: string;
  summaryEn: string;
  summaryZh: string;
  items: CompareItem[];
}

const PROMPTS = {
  street:
    "傍晚的江城老街刚停暴雨，从石阶上方斜向下取景。近处屋檐还滴着水，潮湿青石缝里夹着落叶，一辆旧单车靠在带水珠的砖墙边。半坡有一间开着暖灯的面铺，竹蒸笼冒汽，穿透明雨衣的人收起红伞。远端高架和江面被冷蓝色雾气隔开。水洼同时倒映橙窗和云隙，保留漆皮剥落、伞骨、砖缝与电线交错的细节。",
  reef:
    "仿水下纪录片的广角画面，潜水员从画面右下侧用两束灯照亮陡峭的珊瑚礁。近处玫红海扇的网状骨骼、蓝紫色软珊瑚与白色沙粒清楚可辨，几条银鱼从断崖裂缝成群转向。中部一只海龟掠过橙色海绵，远处的礁壁随深度变成墨蓝。表现灯柱里的浮游颗粒、水面折射形成的光纹，以及不同深度的颜色衰减。",
  library:
    "清晨薄雾中的现代图书馆中庭，玻璃穹顶映着浅蓝天空，木制旋转楼梯通往三层书架。近处是一张带铅笔和翻开地图的长桌，两位读者站在栏杆旁。用自然侧光表现玻璃反射、木纹、书脊和栏杆的透视关系，整洁写实建筑摄影。",
  winter:
    "冬日街头一位戴红色针织围巾的老人正轻轻抱着一只灰白小猫，肩头有几片细小雪花。人物半身近景，眼角皱纹、围巾纤维、猫胡须清晰，远处电车灯形成柔和散景，肤色自然、冷暖光线平衡。",
  breakfast:
    "俯视一张深色木桌上的早餐静物：粗陶杯中的热茶、切开的金黄面包、蓝莓、黄油刀和折好的亚麻餐巾。窗外晨光从左上方照入，呈现蒸汽、杯沿细裂纹、面包气孔、果皮和木桌磨损。",
};

export const compareSuites: CompareSuite[] = [
  {
    id: "wave22",
    tabEn: "B8 vs Wave 22 (4K)",
    tabZh: "B8 对照 Wave 22（4K）",
    beforeLabelEn: "Baseline B8",
    beforeLabelZh: "基线 B8",
    afterLabelEn: "Wave 22 SDMA_0AIV",
    afterLabelZh: "Wave 22 合规优化",
    summaryEn:
      "Four real 4096 × 4096 outputs with identical CPU seeds. Matched 15-image C=5 wall clock fell from 297.32 s to 202.734 s (1.47× vs B8, 2.24× vs 8c) with zero low-bit quantization; 512 px Chinese-CLIP ViT-L/14 mean image cosine is 0.9851.",
    summaryZh:
      "四组同提示词、同 CPU 种子的真实 4096 × 4096 产出。同口径 15 图 C=5 墙钟耗时从 297.32 s 降至 202.734 s（较 B8 1.47×，较 8c 2.24×），零低比特量化；512 px 中文 CLIP ViT-L/14 图像特征余弦均值 0.9851。",
    items: [
      {
        id: "001-zh4k-001",
        seed: 20269031,
        titleEn: "Rainy riverside street",
        titleZh: "雨后江城老街",
        beforeSrc: "gallery/cmp-w22-01-b8.webp",
        afterSrc: "gallery/cmp-w22-01-opt.webp",
        prompt: PROMPTS.street,
        metricsEn: [
          { label: "CLIP image cosine", value: "0.9810", accent: true },
          { label: "Chinese-CLIP (B8 → W22)", value: "0.3779 → 0.3747" },
          { label: "Structural r64 / r4k", value: "0.9857 / 0.9165" },
          { label: "Seed · Size", value: "20269031 · 4096²" },
        ],
        metricsZh: [
          { label: "CLIP 图像余弦", value: "0.9810", accent: true },
          { label: "中文 CLIP（B8 → W22）", value: "0.3779 → 0.3747" },
          { label: "像素相关 r64 / r4k", value: "0.9857 / 0.9165" },
          { label: "种子 · 分辨率", value: "20269031 · 4096²" },
        ],
      },
      {
        id: "002-zh4k-002",
        seed: 20276950,
        titleEn: "Coral reef & sea turtle",
        titleZh: "深海珊瑚礁与海龟",
        beforeSrc: "gallery/cmp-w22-02-b8.webp",
        afterSrc: "gallery/cmp-w22-02-opt.webp",
        prompt: PROMPTS.reef,
        metricsEn: [
          { label: "CLIP image cosine", value: "0.9879", accent: true },
          { label: "Chinese-CLIP (B8 → W22)", value: "0.3339 → 0.3374 (+0.0035)" },
          { label: "Structural r64 / r4k", value: "0.9898 / 0.9662" },
          { label: "Seed · Size", value: "20276950 · 4096²" },
        ],
        metricsZh: [
          { label: "CLIP 图像余弦", value: "0.9879", accent: true },
          { label: "中文 CLIP（B8 → W22）", value: "0.3339 → 0.3374 (+0.0035)" },
          { label: "像素相关 r64 / r4k", value: "0.9898 / 0.9662" },
          { label: "种子 · 分辨率", value: "20276950 · 4096²" },
        ],
      },
      {
        id: "003-holdout-001",
        seed: 20270101,
        titleEn: "Glass-dome library",
        titleZh: "玻璃穹顶图书馆",
        beforeSrc: "gallery/cmp-w22-03-b8.webp",
        afterSrc: "gallery/cmp-w22-03-opt.webp",
        prompt: PROMPTS.library,
        metricsEn: [
          { label: "CLIP image cosine", value: "0.9771", accent: true },
          { label: "Chinese-CLIP (B8 → W22)", value: "0.3957 → 0.3793" },
          { label: "Structural r64 / r4k", value: "0.9516 / 0.7997" },
          { label: "Seed · Size", value: "20270101 · 4096²" },
        ],
        metricsZh: [
          { label: "CLIP 图像余弦", value: "0.9771", accent: true },
          { label: "中文 CLIP（B8 → W22）", value: "0.3957 → 0.3793" },
          { label: "像素相关 r64 / r4k", value: "0.9516 / 0.7997" },
          { label: "种子 · 分辨率", value: "20270101 · 4096²" },
        ],
      },
      {
        id: "004-holdout-002",
        seed: 20270102,
        titleEn: "Winter street portrait",
        titleZh: "冬日围巾与小猫",
        beforeSrc: "gallery/cmp-w22-04-b8.webp",
        afterSrc: "gallery/cmp-w22-04-opt.webp",
        prompt: PROMPTS.winter,
        metricsEn: [
          { label: "CLIP image cosine", value: "0.9943", accent: true },
          { label: "Chinese-CLIP (B8 → W22)", value: "0.3995 → 0.3981" },
          { label: "Structural r64 / r4k", value: "0.9920 / 0.9724" },
          { label: "Seed · Size", value: "20270102 · 4096²" },
        ],
        metricsZh: [
          { label: "CLIP 图像余弦", value: "0.9943", accent: true },
          { label: "中文 CLIP（B8 → W22）", value: "0.3995 → 0.3981" },
          { label: "像素相关 r64 / r4k", value: "0.9920 / 0.9724" },
          { label: "种子 · 分辨率", value: "20270102 · 4096²" },
        ],
      },
    ],
  },
  {
    id: "pr12456",
    tabEn: "PR #12456 StreamPreEncode (1K)",
    tabZh: "PR #12456 流式预编码（1K）",
    beforeLabelEn: "Flag OFF (B=1)",
    beforeLabelZh: "默认关闭（B=1）",
    afterLabelEn: "Flag ON (StreamPreEncode)",
    afterLabelZh: "开启流式批预编码",
    summaryEn:
      "Exact-head Atlas A3 comparison on PR #12456 (@368b0e1, 5 concurrent 1024 × 1024 requests). Isolated 63 GB Qwen3-VL TP=2 encoder speeds up 3.31× (413.06 → 124.61 ms / 5 prompts); steady-state burst makespan drops −387.2 ms (−1.39%) at 0.9917 mean CLIP cosine.",
    summaryZh:
      "PR #12456（@368b0e1）同头真机对比（5 并发 1024 × 1024 请求）。独立 63 GB Qwen3-VL TP=2 编码加速 3.31×（413.06 → 124.61 ms / 5 条），稳态 5 并发 makespan 降低 −387.2 ms（−1.39%），5 组平均 CLIP 图像余弦 0.9917。",
    items: [
      {
        id: "P0",
        seed: 20269031,
        titleEn: "Rainy riverside street",
        titleZh: "雨后江城老街",
        beforeSrc: "gallery/cmp-pr12456-00-off.webp",
        afterSrc: "gallery/cmp-pr12456-00-on.webp",
        prompt: PROMPTS.street,
        metricsEn: [
          { label: "CLIP image cosine", value: "0.9912", accent: true },
          { label: "Chinese-CLIP (OFF → ON)", value: "0.3802 → 0.3753" },
          { label: "PSNR / Pearson r", value: "20.37 dB / 0.9321" },
          { label: "Seed · Size", value: "20269031 · 1024²" },
        ],
        metricsZh: [
          { label: "CLIP 图像余弦", value: "0.9912", accent: true },
          { label: "中文 CLIP（关 → 开）", value: "0.3802 → 0.3753" },
          { label: "PSNR / Pearson r", value: "20.37 dB / 0.9321" },
          { label: "种子 · 分辨率", value: "20269031 · 1024²" },
        ],
      },
      {
        id: "P1",
        seed: 20276950,
        titleEn: "Coral reef & sea turtle",
        titleZh: "深海珊瑚礁与海龟",
        beforeSrc: "gallery/cmp-pr12456-01-off.webp",
        afterSrc: "gallery/cmp-pr12456-01-on.webp",
        prompt: PROMPTS.reef,
        metricsEn: [
          { label: "CLIP image cosine", value: "0.9975", accent: true },
          { label: "Chinese-CLIP (OFF → ON)", value: "0.3636 → 0.3583" },
          { label: "PSNR / Pearson r", value: "28.72 dB / 0.9889" },
          { label: "Seed · Size", value: "20276950 · 1024²" },
        ],
        metricsZh: [
          { label: "CLIP 图像余弦", value: "0.9975", accent: true },
          { label: "中文 CLIP（关 → 开）", value: "0.3636 → 0.3583" },
          { label: "PSNR / Pearson r", value: "28.72 dB / 0.9889" },
          { label: "种子 · 分辨率", value: "20276950 · 1024²" },
        ],
      },
      {
        id: "P2",
        seed: 20270101,
        titleEn: "Glass-dome library",
        titleZh: "玻璃穹顶图书馆",
        beforeSrc: "gallery/cmp-pr12456-02-off.webp",
        afterSrc: "gallery/cmp-pr12456-02-on.webp",
        prompt: PROMPTS.library,
        metricsEn: [
          { label: "CLIP image cosine", value: "0.9878", accent: true },
          { label: "Chinese-CLIP (OFF → ON)", value: "0.3887 → 0.3808" },
          { label: "PSNR / Pearson r", value: "18.15 dB / 0.8947" },
          { label: "Seed · Size", value: "20270101 · 1024²" },
        ],
        metricsZh: [
          { label: "CLIP 图像余弦", value: "0.9878", accent: true },
          { label: "中文 CLIP（关 → 开）", value: "0.3887 → 0.3808" },
          { label: "PSNR / Pearson r", value: "18.15 dB / 0.8947" },
          { label: "种子 · 分辨率", value: "20270101 · 1024²" },
        ],
      },
      {
        id: "P3",
        seed: 20270102,
        titleEn: "Winter street portrait",
        titleZh: "冬日围巾与小猫",
        beforeSrc: "gallery/cmp-pr12456-03-off.webp",
        afterSrc: "gallery/cmp-pr12456-03-on.webp",
        prompt: PROMPTS.winter,
        metricsEn: [
          { label: "CLIP image cosine", value: "0.9883", accent: true },
          { label: "Chinese-CLIP (OFF → ON)", value: "0.4115 → 0.4128 (+0.0013)" },
          { label: "PSNR / Pearson r", value: "17.69 dB / 0.8529" },
          { label: "Seed · Size", value: "20270102 · 1024²" },
        ],
        metricsZh: [
          { label: "CLIP 图像余弦", value: "0.9883", accent: true },
          { label: "中文 CLIP（关 → 开）", value: "0.4115 → 0.4128 (+0.0013)" },
          { label: "PSNR / Pearson r", value: "17.69 dB / 0.8529" },
          { label: "种子 · 分辨率", value: "20270102 · 1024²" },
        ],
      },
      {
        id: "P4",
        seed: 20270103,
        titleEn: "Morning breakfast still life",
        titleZh: "晨光木桌早餐静物",
        beforeSrc: "gallery/cmp-pr12456-04-off.webp",
        afterSrc: "gallery/cmp-pr12456-04-on.webp",
        prompt: PROMPTS.breakfast,
        metricsEn: [
          { label: "CLIP image cosine", value: "0.9939", accent: true },
          { label: "Chinese-CLIP (OFF → ON)", value: "0.3484 → 0.3310" },
          { label: "PSNR / Pearson r", value: "24.64 dB / 0.9794" },
          { label: "Seed · Size", value: "20270103 · 1024²" },
        ],
        metricsZh: [
          { label: "CLIP 图像余弦", value: "0.9939", accent: true },
          { label: "中文 CLIP（关 → 开）", value: "0.3484 → 0.3310" },
          { label: "PSNR / Pearson r", value: "24.64 dB / 0.9794" },
          { label: "种子 · 分辨率", value: "20270103 · 1024²" },
        ],
      },
    ],
  },
];

export interface UpstreamPR {
  id: string;
  stageNum: string;
  stageEn: string;
  stageZh: string;
  repoName: string;
  number: string;
  url: string;
  author: string;
  authorUrl: string;
  commit: string;
  titleEn: string;
  titleZh: string;
  headlineMetric: string;
  headlineUnitEn: string;
  headlineUnitZh: string;
  subMetricEn: string;
  subMetricZh: string;
  summaryEn: string;
  summaryZh: string;
  badgesEn: string[];
  badgesZh: string[];
  featured?: boolean;
}

export const upstreamPRs: UpstreamPR[] = [
  {
    id: "pr-12456",
    stageNum: "01",
    stageEn: "Text Encode",
    stageZh: "文本预编码",
    repoName: "vllm-project/vllm-omni",
    number: "#12456",
    url: "https://github.com/vllm-project/vllm-omni/pull/12456",
    author: "Thebearcoding",
    authorUrl: coauthor,
    commit: "368b0e1",
    titleEn: "Opt-in streaming batch text pre-encoding (StreamPreEncode)",
    titleZh: "可选流式并发文本批预编码（StreamPreEncode）",
    headlineMetric: "3.31×",
    headlineUnitEn: "isolated 63 GB Qwen3-VL TP=2 encode",
    headlineUnitZh: "独立 63 GB Qwen3-VL TP=2 编码加速",
    subMetricEn: "413.06 → 124.61 ms / 5 prompts · −387.2 ms steady-state E2E makespan · 0.9917 CLIP cos",
    subMetricZh: "413.06 → 124.61 ms / 5 条 · 稳态 5 并发 makespan −387.2 ms · CLIP 余弦 0.9917",
    summaryEn:
      "Batches queued pure-text requests once per request_id (zero cross-request caching, off by default) with abort()-safe wakeup and strict per-step TokenRefiner preservation.",
    summaryZh:
      "默认关闭，仅对排队中的纯文本请求按 request_id 一次性合批预编码（零跨请求缓存），支持 abort() 安全唤醒并完整保留每步 TokenRefiner 计算。",
    badgesEn: ["OPEN · MERGEABLE", "Priority: high", "DCO + RTD ✓", "20/20 tests"],
    badgesZh: ["OPEN · 可合并", "Priority: high", "DCO + RTD ✓", "20/20 单测"],
  },
  {
    id: "pr-12454",
    stageNum: "02",
    stageEn: "DiT Cross-Die",
    stageZh: "DiT 跨芯互联",
    repoName: "vllm-project/vllm-omni",
    number: "#12454",
    url: "https://github.com/vllm-project/vllm-omni/pull/12454",
    author: "Thebearcoding",
    authorUrl: coauthor,
    commit: "86e95be",
    titleEn: "Lock-free cross-die SDMA IPC runtime & graph-safe weight ring",
    titleZh: "无锁跨芯 SDMA IPC 运行时与图安全权重环",
    headlineMetric: "1.32×",
    headlineUnitEn: "NPUGraph bandwidth (175.9 GB/s/dir)",
    headlineUnitZh: "NPUGraph 单向带宽（175.9 GB/s）",
    subMetricEn: "2.883 → 2.191 ms/layer · 11.5× faster 8-layer capture (35.6 → 3.1 ms) · max_abs 0.0",
    subMetricZh: "2.883 → 2.191 ms/层 · 8 层图捕获提速 11.5×（35.6 → 3.1 ms）· 全载荷 0 误差",
    summaryEn:
      "Pure Python ctypes over libascendcl.so with zero C++/Triton build deps, FRACTAL_NZ support, two-rank consensus rollback, and graph-replayable aclrtMemcpyAsync transfers.",
    summaryZh:
      "纯 Python + ctypes 封装 libascendcl.so，零 C++/Triton 编译依赖，支持 FRACTAL_NZ、双向共识异常回滚及 NPUGraph 图捕获直通搬运。",
    badgesEn: ["OPEN · MERGEABLE", "enhancement", "DCO + RTD ✓", "16/16 tests"],
    badgesZh: ["OPEN · 可合并", "enhancement", "DCO + RTD ✓", "16/16 单测"],
  },
  {
    id: "pr-12464",
    stageNum: "03",
    stageEn: "4K VAE Stitch",
    stageZh: "4K VAE 拼接",
    repoName: "vllm-project/vllm-omni",
    number: "#12464",
    url: pr,
    author: "wu-jintao",
    authorUrl: owner,
    commit: "02c759e",
    titleEn: "Reduce MiniMax-H3-Image VAE tile assembly memory and latency",
    titleZh: "降低 MiniMax-H3-Image 4K VAE 图块拼接显存与延迟",
    headlineMetric: "−924.76",
    headlineUnitEn: "MiB peak framework allocation per die",
    headlineUnitZh: "MiB 每芯框架峰值显存分配降低",
    subMetricEn: "3,087.52 → 2,162.75 MiB · 9.896 → 8.723 ms 4K assembly · byte-identical PNGs",
    subMetricZh: "3,087.52 → 2,162.75 MiB · 4K 合成拼接 9.896 → 8.723 ms · 输出逐字节一致",
    summaryEn:
      "Preserves only the left-neighbor edge strips needed at 64 px intersections across 441 tiles and copies runs directly into the output buffer. Independently verified on CUDA by twu3202.",
    summaryZh:
      "在 441 块 64 像素交叠区仅保留必要的左邻原始边条，分组将矩形区域直接写入输出张量；已获社区成员 twu3202 的 CUDA 独立复测。",
    badgesEn: ["OPEN · MERGEABLE", "CUDA verified", "136 CPU tests", "0 RGB diff"],
    badgesZh: ["OPEN · 可合并", "CUDA 复测通过", "136 CPU 单测", "0 像素差异"],
  },
  {
    id: "pr-12455",
    stageNum: "04",
    stageEn: "Host SHM Ring",
    stageZh: "宿主机共享内存环",
    repoName: "vllm-project/vllm-omni",
    number: "#12455",
    url: "https://github.com/vllm-project/vllm-omni/pull/12455",
    author: "Thebearcoding",
    authorUrl: coauthor,
    commit: "4ed46cd",
    titleEn: "Pre-faulted lock-free POSIX SHM ring & reusable pinned D2H buffer",
    titleZh: "预缺页无锁 POSIX 共享内存环与可复用锁页 D2H 缓冲",
    headlineMetric: "12.63×",
    headlineUnitEn: "faster 4K /dev/shm IPC transfer",
    headlineUnitZh: "4K /dev/shm 跨进程传输提速",
    subMetricEn: "36.42 → 2.88 ms/frame on ARM64 · −12.7× minor page faults · posix_fallocate SIGBUS guard",
    subMetricZh: "ARM64 实测 36.42 → 2.88 ms/帧 · 缺页减少 12.7× · posix_fallocate 防 SIGBUS",
    summaryEn:
      "Hardware-agnostic (CUDA / Ascend NPU / ROCm / CPU) ring eliminating per-frame shm_open, mmap, and pinned-memory churn; cited in upstream RFC #12231 with resource_tracker ownership guards.",
    summaryZh:
      "全硬件通用（CUDA / Ascend NPU / ROCm / CPU），消除 4K 每帧 shm_open/mmap/锁页抖动，获上游 RFC #12231 引用并内置 resource_tracker 隔离保护。",
    badgesEn: ["OPEN · MERGEABLE", "Cited in RFC #12231", "DCO + RTD ✓", "32/32 tests"],
    badgesZh: ["OPEN · 可合并", "获 RFC #12231 引用", "DCO + RTD ✓", "32/32 单测"],
  },
  {
    id: "pr-10435",
    stageNum: "05",
    stageEn: "Skill & Audit",
    stageZh: "昇腾技能与审计",
    repoName: "Ascend/model-agent",
    number: "#10435",
    url: "https://gitcode.com/Ascend/model-agent/pull/10435",
    author: "Thebearcoding",
    authorUrl: coauthor,
    commit: "89581fc3",
    titleEn: "Ascend A3 MiniMax-H3-Image optimization skill, compliance CLI & full report",
    titleZh: "昇腾 A3 MiniMax-H3-Image 推理调优 Skill、合规审计工具与完整报告",
    headlineMetric: "97/100",
    headlineUnitEn: "official evaluate_skills Tier 1 score",
    headlineUnitZh: "官方 evaluate_skills Tier 1 评分",
    subMetricEn: "lint_skill 9/9 PASS · verify_report PASS · 10/10 unittest · atomgit-bot 0 issues",
    subMetricZh: "lint 9/9 PASS · 报告校验 PASS · 10/10 单测 · atomgit-bot 零问题通过",
    summaryEn:
      "Packages our full Atlas 800I A3 750W TDP Roofline methodology, AST + shlex rule-compliance auditor, 7 documented NO-GO experiments, and all upstream PR validations into a reusable Ascend skill.",
    summaryZh:
      "将 750W TDP Roofline 分析、AST + shlex 自动化合规审计脚本、7 项 NO-GO 避坑记录及全套上游 PR 实测打包为可复用昇腾调优 Skill。",
    badgesEn: ["OPEN · 1 commit", "ascend-cla/yes", "Tier 1 (97/100)", "atomgit-bot ✓"],
    badgesZh: ["OPEN · 单提交", "ascend-cla/yes", "Tier 1 (97/100)", "atomgit-bot ✓"],
    featured: true,
  },
];

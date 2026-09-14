/* MMKG LiteGraph — 大规模图自绘canvas渲染器（固定布局 + 视口裁剪 + Zoom/degree LOD）。
 *
 * 为什么存在：G6 每个节点/边都是一个显示对象，且**每次渲染都要遍历整棵显示对象树**
 * （@antv/g 的 syncHierarchy；脏矩形渲染默认关闭），代价随元素数线性增长——4万+节点
 * 会冻结浏览器，2千节点也已经每帧白白烧掉一个CPU核。本渲染器只持有纯数据数组：
 * - 适用：任何**服务端已给坐标**的图（全量图谱、核心子图，T-099 起核心子图也走这里）；
 * - 布局：坐标由服务端全局力导向一次算好并缓存，本渲染器**不做布局计算**；
 * - Zoom+Degree LOD（D-152）：远景只显示 degree 最高的一小部分核心节点，
 *   放大逐渐出现低度节点；节点坐标固定不变，LOD只控制显示数量。
 *   全量图与核心子图**用同一套规则**（T-100）：核心子图曾经"全显"（一次性画满
 *   8000 个），结果近邻间距只有 5.2 世界单位、93.6% 的节点互相压住——比全量图更糊；
 *   同一张图"画多少"由这条曲线决定，与布局无关；
 * - 渲染：每帧只绘制视口内+当前LOD档位内元素；远视角节点画点、边只画
 *   两端可见者；节点屏幕半径有界；标签按视口内重要度+碰撞让位分级显示；
 * - 交互：非线性滚轮缩放（以鼠标为原点）、拖拽平移、悬停/点击命中。
 * 平移/缩放只更新相机并**按需重绘**（无持续动画循环，静止时零CPU占用）。
 */
(function () {
  'use strict';

  var MIN_ZOOM = 0.05;
  var MAX_ZOOM = 8;
  var EDGE_MIN_ZOOM = 0.04; // 低于MIN_ZOOM，保证最小缩放也保留边骨架（图不会全白）
  var MAX_NODE_RADIUS = 14;
  // 屏幕视觉LOD（D-152）：节点屏幕半径有界
  var MAX_SCREEN_R = 9;            // 节点屏幕半径上限（放大不再无限变大）
  var FIT_FILL = 0.95;             // "适应视图"填充率（1.0=紧贴边缘；旧值0.92留白偏多）
  var MAX_STRETCH = 1.45;          // 按轴拉伸布局的最大比例（T-089/T-090）：
                                   // 2.2 在超宽屏上会把图谱拉得明显发扁，收敛到 1.45；
                                   // 拉伸被上限截断时用"略微放大"补足观感（见 fit）。
  // 连续渐进显示（D-153）：每节点固定revealZoom，zoom连续变化时节点逐个淡入
  var REVEAL_MIN = 0.16;           // importance=1（最高degree）的revealZoom
  var REVEAL_MAX = 2.2;            // importance=0（最低degree）的revealZoom
  var REVEAL_JITTER = 0.05;        // 同degree节点的确定性小偏移幅度（摊开出现时间）
  var FADE_RANGE = 0.06;           // 淡入zoom区间（opacity 0→1、size小→正常）
  var FADE_EPS = 0.015;            // 小hysteresis：淡入区间整体前移量（进入/退出差）
  var REVEAL_BUCKETS = 60;         // 内部小bucket数（每跨一个只多一小批节点）
  var CORE_ALWAYS = 400;           // 任何缩放下都可见的核心骨架节点数（degree最高的一批）
  var LABEL_MIN_ZOOM = 0.16;       // 低于此：完全不画标签（远景看结构）。                                   // T-083：原为0.6，导致"标签开关打开但默认视图一个标签都没有"；
                                   // 0.16 略高于核心骨架的reveal下限，fit视图即可读到标签。
  var LABEL_GRID_COLS = 6;         // 标签视口分格（每格取该格degree最高的k个）
  var LABEL_GRID_ROWS = 5;
  var LABEL_MAX_CHARS = 14;        // 标签截断长度（超出加省略号）
  var LABEL_CELL = 4;              // 碰撞检测网格单元（屏幕px）
  var LABEL_BOX_H = 16;            // 标签底片高度（12px字号 + 上下各2px内边距）
  var LABEL_TEXT_COLOR = '#334155'; // 标签文字（在白底片上，比纯灰更清楚）

  function create(containerId, options) {
    var container = document.getElementById(containerId);
    if (!container) { throw new Error('LiteGraph容器不存在：' + containerId); }
    var canvas = document.createElement('canvas');
    canvas.style.cssText = 'position:absolute;left:0;top:0;width:100%;height:100%;';
    container.appendChild(canvas);
    var ctx = canvas.getContext('2d');

    var colors = options.colors || {};
    var showLabels = !!options.showLabels;
    var onNodeClick = options.onNodeClick || null;
    var onNodeHover = options.onNodeHover || null;
    var onNodeLeave = options.onNodeLeave || null;
    var onZoomChange = options.onZoomChange || null;

    var nodes = (options.nodes || []).map(function (n) {
      var familyColor = colors[n.family] || '#9AA3AF';
      var r = parseInt(familyColor.slice(1, 3), 16);
      var g = parseInt(familyColor.slice(3, 5), 16);
      var b = parseInt(familyColor.slice(5, 7), 16);
      return {
        id: n.id, name: n.name, family: n.family,
        degree: n.degree || 0, mentionCount: n.mentionCount || 0,
        country: n.country, status: n.status,
        hasContent: !!n.hasContent,   // 有简介或图片（筛选依据，T-081）
        hidden: false,                // 被筛选隐藏（增量筛选，不重建图）
        size: Math.min(n.size || 8, MAX_NODE_RADIUS),
        x: n.x == null ? 0 : n.x,
        y: n.y == null ? 0 : n.y,
        // 原始布局坐标：按轴拉伸适配时以它为基准反复重算（T-089）
        x0: n.x == null ? 0 : n.x,
        y0: n.y == null ? 0 : n.y,
        r: r, g: g, b: b,
      };
    });
    var edges = options.edges || [];
    var nodeById = {};
    nodes.forEach(function (n) { nodeById[n.id] = n; });
    // 布局拉伸状态（T-089）：坐标 = 中心 + (原始坐标-中心) × 各轴比例
    var stretch = { sx: 1, sy: 1, cx: 0, cy: 0 };
    // 节点按族预排序：绘制时单遍扫描、族切换才换填充色（避免按族反复全量遍历）
    var familyOrder = Object.keys(colors);
    var familyRank = {};
    familyOrder.forEach(function (f, i) { familyRank[f] = i; });
    var sortedNodes = nodes.slice().sort(function (a, b) {
      var ra = a.family in familyRank ? familyRank[a.family] : familyOrder.length;
      var rb = b.family in familyRank ? familyRank[b.family] : familyOrder.length;
      if (ra !== rb) { return ra - rb; }
      return a.id - b.id;
    });
    // hover命中空间索引（D-156）：静态网格桶，避免每次pointermove全量遍历4万节点。
    // 坐标会随"按轴拉伸"变化，所以封装成函数，拉伸后重建（T-089）。
    var HIT_CELL = 100;
    var hitBuckets = {};
    function buildHitBuckets() {
      hitBuckets = {};
      for (var i = 0; i < nodes.length; i++) {
        var n = nodes[i];
        var hk = (Math.floor(n.x / HIT_CELL) + 4096) * 8192 +
          (Math.floor(n.y / HIT_CELL) + 4096);
        if (!hitBuckets[hk]) { hitBuckets[hk] = []; }
        hitBuckets[hk].push(n);
      }
    }
    buildHitBuckets();
    // 重要节点排序（degree降序、mention降序）：revealZoom计算与标签候选用
    var topNodes = nodes.slice().sort(function (a, b) {
      if (b.degree !== a.degree) { return b.degree - a.degree; }
      if (b.mentionCount !== a.mentionCount) { return b.mentionCount - a.mentionCount; }
      return a.id - b.id;
    });
    // 连续渐进显示（D-153）：每节点固定revealZoom——degree percentile连续
    // 映射到[REVEAL_MIN, REVEAL_MAX]，同degree节点加确定性hash小偏移摊开；
    // 内部按revealZoom分成REVEAL_BUCKETS个小bucket（按族排序），绘制时全显
    // bucket走族批量、当前fade bucket逐个淡入——视觉连续且不逐帧全量排序。
    function hashUnit(id) {
      var s = String(id);
      var h = 0;
      for (var hi = 0; hi < s.length; hi++) { h = (h * 31 + s.charCodeAt(hi)) | 0; }
      return (((h % 1000) + 1000) % 1000) / 1000 * 2 - 1;  // [-1, 1]
    }
    var rankIndex = {};
    topNodes.forEach(function (n, i) { rankIndex[n.id] = i; });
    var denom = Math.max(1, topNodes.length - 1);
    nodes.forEach(function (n) {
      var rank = rankIndex[n.id] != null ? rankIndex[n.id] : topNodes.length - 1;
      var importance = 1 - rank / denom;
      var jitter = hashUnit(n.id) * REVEAL_JITTER;
      n.revealZoom = REVEAL_MIN + importance * (REVEAL_MAX - REVEAL_MIN) + jitter;
      // 核心骨架恒可见（D-159修D-153遗漏）：若不这样，把图缩到REVEAL_MIN(0.16)
      // 以下（最小缩放0.05）会得到一张全白画布——最高degree的这批节点在任何
      // 缩放档都至少以淡入形态出现，缩到底也保留"骨架+边"的全局上下文。
      if (rank < CORE_ALWAYS) { n.revealZoom = MIN_ZOOM - 0.02; }
    });
    var bucketStep = (REVEAL_MAX - REVEAL_MIN) / REVEAL_BUCKETS;
    var nodeBuckets = [];
    for (var bi = 0; bi < REVEAL_BUCKETS; bi++) { nodeBuckets.push([]); }
    nodes.forEach(function (n) {
      var j = Math.floor((n.revealZoom - REVEAL_MIN) / bucketStep);
      j = Math.max(0, Math.min(REVEAL_BUCKETS - 1, j));
      nodeBuckets[j].push(n);
    });
    nodeBuckets.forEach(function (arr) {
      arr.sort(function (a, b) {
        var ra = a.family in familyRank ? familyRank[a.family] : familyOrder.length;
        var rb = b.family in familyRank ? familyRank[b.family] : familyOrder.length;
        if (ra !== rb) { return ra - rb; }
        return a.id - b.id;
      });
    });
    // bucket累计节点数（与视口无关的"全局显示集合大小"，调试/验证用）
    var cumNodes = [];
    var cumTotal = 0;
    nodeBuckets.forEach(function (arr) {
      cumTotal += arr.length;
      cumNodes.push(cumTotal);
    });
    // 边按 max(两端revealZoom) 分桶：与节点同步淡入（bucket级alpha）
    // 端点节点对象**一次性解析并存进边**（D-159）：绘制循环每帧要访问两端坐标，
    // 之前每条边每帧做两次字符串id字典查找（6万边=12万次/帧），是放大档的主要开销
    var edgeBuckets = [];
    for (var bi = 0; bi < REVEAL_BUCKETS; bi++) { edgeBuckets.push([]); }
    edges.forEach(function (e) {
      var s = nodeById[e.source];
      var t = nodeById[e.target];
      if (!s || !t) { return; }
      e.s = s;
      e.t = t;
      var rv = Math.max(s.revealZoom, t.revealZoom);
      var j = Math.floor((rv - REVEAL_MIN) / bucketStep);
      j = Math.max(0, Math.min(REVEAL_BUCKETS - 1, j));
      edgeBuckets[j].push(e);
    });
    var lastRevealBucket = 0;    // 最近一帧全显bucket边界（调试/验证用）
    var lastVisibleNodes = 0;    // 最近一帧视口内绘制节点数（调试/验证用）
    var lastFadeNodes = 0;       // 最近一帧处于淡入中的节点数（调试/验证用）
    var lastRevealTotal = 0;     // 全局显示集合大小（与视口无关，单调递增）
    var lastLabelCandidates = 0; // 最近一次标签候选数（调试/验证用）

    var width = 0;
    var height = 0;
    var dpr = 1;
    // 动态分辨率（T-084）：不同机器的窗口大小/DPI/GPU 差别很大，"每帧画多少像素"
    // 才是顺滑与否的分水岭。这里在**连续渲染**（动画/拖拽/滚轮）期间量帧间隔，
    // 间隔明显变长就降低后备缓冲分辨率（0.6x~1x），恢复后自动升回——
    // 类似游戏里的动态分辨率，肉眼几乎看不出，但能保证不掉帧。
    var renderScale = 1;
    var frameGaps = [];
    var lastDrawAt = 0;
    var perfChecks = 0;   // 已执行的自动质量评估次数（调试/诊断用）
    var cam = { x: 0, y: 0, k: 1 };
    // 增量筛选（T-081）：筛选只翻转每节点的 hidden 标记，不重建实例、不重置视野。
    // 旧实现每次点筛选芯片都会重建整个 lite 实例（4万节点重排+重新fit），
    // 既慢又把用户当前的缩放/位置冲掉。
    var filterSpec = null;
    var lastHiddenNodes = 0;
    var lastHiddenEdges = 0;
    var hovered = null;
    var selectedId = null;        // 选中实体（点击/搜索聚焦）
    var selectedNeighbors = null; // 选中实体的一跳邻居id集合
    var focusNodes = null;        // 选中实体+邻居节点数组（预存，绘制免全量遍历）
    var focusEdges = [];          // 选中实体的关联边（预存，免每帧扫全部边）
    var animation = null;         // 相机过渡动画句柄
    var disposed = false;
    var pointer = { down: false, moved: false, downX: 0, downY: 0, camAtDown: null };
    var drawCalls = 0;
    var drawTimeTotal = 0;
    var lastMaxScreenR = 0;   // 最近一帧可见节点的最大屏幕半径（调试/验证用）
    var lastLabelCount = 0;   // 最近一帧实际绘制的标签数（调试/验证用）
    // 低缩放点状节点的半分辨率像素缓冲（putImageData体积仅1/4，drawImage GPU放大）
    var dotCanvas = document.createElement('canvas');
    var dotCtx = dotCanvas.getContext('2d');
    var dotImage = null;
    var dotBuffer = null;
    var dotW = 0;
    var dotH = 0;
    var DOT_SCALE = 0.5;
    var IMAGE_DOT_MAX_ZOOM = 0.3; // 低于该缩放：点全部走像素直写

    function sizeCanvas() {
      dpr = window.devicePixelRatio || 1;
      width = container.clientWidth || 1;
      height = container.clientHeight || 1;
      // 只在尺寸真的变化时才写 canvas.width/height：赋值会重置整个后备缓冲
      // （清空+可能重新分配），每帧无条件赋值在高分屏上是可观的固定开销
      var scale = dpr * renderScale;
      var pw = Math.round(width * scale);
      var ph = Math.round(height * scale);
      if (canvas.width !== pw) { canvas.width = pw; }
      if (canvas.height !== ph) { canvas.height = ph; }
    }

    /** 动态画布分辨率：连续渲染的帧间隔中位数偏高就降档，恢复后升回。 */
    function autoQuality(nowMs) {
      if (lastDrawAt && nowMs - lastDrawAt < 60) {
        frameGaps.push(nowMs - lastDrawAt);
        if (frameGaps.length > 40) { frameGaps.shift(); }
      }
      lastDrawAt = nowMs;
      if (frameGaps.length < 20) { return; }
      var sorted = frameGaps.slice().sort(function (a, b) { return a - b; });
      var median = sorted[Math.floor(sorted.length / 2)];
      frameGaps = [];
      perfChecks++;
      if (median > 22 && renderScale > 0.7) {
        renderScale = Math.max(0.7, renderScale * 0.85);   // 下限0.7：再低标签就明显发糊
        sizeCanvas();
      } else if (median <= 17.5 && renderScale < 1) {
        renderScale = Math.min(1, renderScale / 0.85);
        sizeCanvas();
      }
    }

    // 帧内合帧重绘（D-159）：滚轮/拖拽/悬停事件在高刷新率下每帧可触发多次，
    // 每次同步draw()会让一帧内重复全量重绘2~4次（实测放大档单次4~10ms），
    // 表现为拖拽发黏。改为"标记脏 + 每帧至多绘制一次"。
    var framePending = false;
    function requestDraw() {
      if (framePending || disposed) { return; }
      framePending = true;
      requestAnimationFrame(function () {
        framePending = false;
        draw();
      });
    }

    // 交互期降载（D-159）：拖拽/缩放是连续帧，标签（每帧上百次strokeText+fillText）
    // 与6万条边的光栅化是实打实的开销；停手后**淡入**回归全质量（settle），
    // 而不是"啪"地弹出来（T-084）。
    var interacting = false;
    var interactTimer = 0;
    var settle = 1;          // 0→1：降载帧到全质量帧之间的标签/边淡入系数
    var settleRaf = 0;

    function startSettle() {
      if (disposed) { return; }
      if (settleRaf) { cancelAnimationFrame(settleRaf); }
      var t0 = performance.now();
      var dur = 170;
      settle = 0;
      function step(now) {
        if (disposed) { settleRaf = 0; settle = 1; return; }
        var t = Math.min(1, (now - t0) / dur);
        settle = t * t * (3 - 2 * t);
        draw();
        if (t < 1) { settleRaf = requestAnimationFrame(step); }
        else { settleRaf = 0; settle = 1; }
      }
      settleRaf = requestAnimationFrame(step);
    }

    function markInteracting() {
      interacting = true;
      if (settleRaf) { cancelAnimationFrame(settleRaf); settleRaf = 0; settle = 1; }
      if (interactTimer) { clearTimeout(interactTimer); }
      interactTimer = setTimeout(function () {
        interacting = false;
        startSettle();
      }, 150);
    }

    function bounds() {
      // 只按"当前可见（未被筛选隐藏）"的节点取包围盒：筛选后"适应视图"
      // 应当框住真正显示出来的内容，而不是把视野撑到已隐藏的节点上（T-081）
      var minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
      nodes.forEach(function (n) {
        if (n.hidden) { return; }
        if (n.x < minX) { minX = n.x; }
        if (n.y < minY) { minY = n.y; }
        if (n.x > maxX) { maxX = n.x; }
        if (n.y > maxY) { maxY = n.y; }
      });
      if (minX === Infinity) { return { minX: 0, minY: 0, maxX: 1, maxY: 1 }; }
      return { minX: minX, minY: minY, maxX: maxX, maxY: maxY };
    }

    function clampZoom(k) {
      return Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, k));
    }

    /** 圆角矩形路径（标签底片用；canvas 无内置 roundRect，保持零依赖手绘）。 */
    function roundRect(c, x, y, w, h, r) {
      var radius = Math.min(r, w / 2, h / 2);
      c.beginPath();
      c.moveTo(x + radius, y);
      c.lineTo(x + w - radius, y);
      c.quadraticCurveTo(x + w, y, x + w, y + radius);
      c.lineTo(x + w, y + h - radius);
      c.quadraticCurveTo(x + w, y + h, x + w - radius, y + h);
      c.lineTo(x + radius, y + h);
      c.quadraticCurveTo(x, y + h, x, y + h - radius);
      c.lineTo(x, y + radius);
      c.quadraticCurveTo(x, y, x + radius, y);
      c.closePath();
    }

    /* ---------- 增量筛选（T-081） ---------- */

    function passesFilter(n) {
      if (!filterSpec) { return true; }
      if (filterSpec.families && !filterSpec.families[n.family]) { return false; }
      if (filterSpec.countries && !filterSpec.countries[n.country || '未标注']) { return false; }
      if (filterSpec.statuses && !filterSpec.statuses[n.status || '未标注']) { return false; }
      if (filterSpec.contentOnly && !n.hasContent) { return false; }
      return true;
    }

    function applyFilter(spec) {
      filterSpec = spec || null;
      var visibleNodes = 0;
      var visibleEdges = 0;
      for (var i = 0; i < nodes.length; i++) {
        var n = nodes[i];
        n.hidden = !passesFilter(n);
        if (!n.hidden) { visibleNodes++; }
      }
      for (var j = 0; j < edges.length; j++) {
        var e = edges[j];
        var relationOk = !filterSpec || !filterSpec.relations ||
          !!filterSpec.relations[e.relation];
        e.hidden = !relationOk || e.s.hidden || e.t.hidden;
        if (!e.hidden) { visibleEdges++; }
      }
      lastHiddenNodes = nodes.length - visibleNodes;
      lastHiddenEdges = edges.length - visibleEdges;
      if (hovered && hovered.hidden) { hovered = null; }
      draw();
    }

    /** 当前缩放下**实际会显示**的节点包围盒（reveal LOD + 筛选都算进去）。
     *  一律用**原始布局坐标**（x0/y0）计算：拉伸只影响屏幕观感，不参与适配迭代，
     *  否则"拉伸→包围盒变→再拉伸"会自激。全部为空时返回 null。 */
    function revealedBounds(k) {
      var minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
      var limit = k + FADE_EPS;
      for (var i = 0; i < nodes.length; i++) {
        var n = nodes[i];
        if (n.hidden || n.revealZoom > limit) { continue; }
        if (n.x0 < minX) { minX = n.x0; }
        if (n.x0 > maxX) { maxX = n.x0; }
        if (n.y0 < minY) { minY = n.y0; }
        if (n.y0 > maxY) { maxY = n.y0; }
      }
      if (minX === Infinity) { return null; }
      return { minX: minX, minY: minY, maxX: maxX, maxY: maxY };
    }

    /** 按轴拉伸布局坐标（T-089，对齐 AeroLube 的 fitScales 做法）：
     *  画布宽高比与"实际显示节点"的包围盒宽高比往往不一致，等比适配会让较宽
     *  的那一轴留出大片空白（2560 宽实测横向只填 68%）。这里把坐标按轴拉伸到
     *  填满画布——**节点半径与字号不变**（它们按 cam.k 画），只改间距，
     *  所以"图变大"而不"字变大"。 */
    function applyStretch(sx, sy, cx, cy) {
      if (Math.abs(sx - stretch.sx) < 0.002 && Math.abs(sy - stretch.sy) < 0.002 &&
          Math.abs(cx - stretch.cx) < 0.5 && Math.abs(cy - stretch.cy) < 0.5) {
        return false;
      }
      stretch.sx = sx; stretch.sy = sy; stretch.cx = cx; stretch.cy = cy;
      for (var i = 0; i < nodes.length; i++) {
        var n = nodes[i];
        n.x = cx + (n.x0 - cx) * sx;
        n.y = cy + (n.y0 - cy) * sy;
      }
      buildHitBuckets();   // 命中索引基于坐标，坐标变了必须重建
      return true;
    }

    function fit() {
      sizeCanvas();
      // ① 按"实际显示出来的节点"求等比缩放（迭代到不动点：放大→出现更多节点→
      //    包围盒变大→收敛），用原始坐标，与拉伸解耦。起点取**全量包围盒**的适配值
      //    （不要从 MIN_ZOOM 的极小核心集起步：那会让第一次猜测过大、迭代不易收敛）。
      var b = bounds();
      var bw = Math.max(b.maxX - b.minX, 1);
      var bh = Math.max(b.maxY - b.minY, 1);
      var k = clampZoom(Math.min(width / bw, height / bh) * FIT_FILL);
      for (var pass = 0; pass < 6; pass++) {
        var rb = revealedBounds(k);
        if (!rb) { break; }
        var rw = Math.max(rb.maxX - rb.minX, 1);
        var rh = Math.max(rb.maxY - rb.minY, 1);
        var next = clampZoom(Math.min(width / rw, height / rh) * FIT_FILL);
        if (Math.abs(next - k) < 0.004) { k = next; break; }
        k = next;
      }
      // ② 以该缩放为准，按轴拉伸坐标把两个方向都填满（限制最大拉伸比，避免过度变形）
      var rbf = revealedBounds(k) || bounds();
      var rwf = Math.max(rbf.maxX - rbf.minX, 1);
      var rhf = Math.max(rbf.maxY - rbf.minY, 1);
      var cx = (rbf.minX + rbf.maxX) / 2;
      var cy = (rbf.minY + rbf.maxY) / 2;
      var sx = Math.max(1, Math.min(MAX_STRETCH, (width * FIT_FILL) / (rwf * k)));
      var sy = Math.max(1, Math.min(MAX_STRETCH, (height * FIT_FILL) / (rhf * k)));
      // 拉伸被上限截断时（超宽屏/极窄窗），用"略微放大 + 裁掉最外层稀疏节点"补足：
      // 视口内那几个外围低度节点本来也不承载信息，比"把图谱横向拉扁"更好看。
      var shortfall = Math.max(
        ((width * FIT_FILL) / (rwf * k)) / sx,
        ((height * FIT_FILL) / (rhf * k)) / sy);
      if (shortfall > 1.02) {
        k = clampZoom(k * Math.min(1.15, Math.sqrt(shortfall)));
      }
      applyStretch(sx, sy, cx, cy);
      cam.k = k;
      cam.x = cx;
      cam.y = cy;
      lastFit = {
        k: +k.toFixed(4), rw: Math.round(rwf), rh: Math.round(rhf),
        sx: +sx.toFixed(2), sy: +sy.toFixed(2),
        needSx: +((width * FIT_FILL) / (rwf * k)).toFixed(2),
        needSy: +((height * FIT_FILL) / (rhf * k)).toFixed(2),
      };
    }
    var lastFit = null;

    /** 已显示节点在**屏幕坐标**下的跨度与填充率（诊断用：验证"适应视图"是否填满）。 */
    function revealedScreenExtent() {
      var minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
      var limit = cam.k + FADE_EPS;
      for (var i = 0; i < nodes.length; i++) {
        var n = nodes[i];
        if (n.hidden || n.revealZoom > limit) { continue; }
        var sx = (n.x - cam.x) * cam.k + width / 2;
        var sy = (n.y - cam.y) * cam.k + height / 2;
        if (sx < minX) { minX = sx; }
        if (sx > maxX) { maxX = sx; }
        if (sy < minY) { minY = sy; }
        if (sy > maxY) { maxY = sy; }
      }
      if (minX === Infinity) { return null; }
      return {
        w: Math.round(maxX - minX), h: Math.round(maxY - minY),
        fillX: +((maxX - minX) / width).toFixed(2),
        fillY: +((maxY - minY) / height).toFixed(2),
      };
    }

    function screenToWorld(px, py) {
      return [
        cam.x + (px - width / 2) / cam.k,
        cam.y + (py - height / 2) / cam.k,
      ];
    }

    function draw() {
      if (disposed) { return; }
      var t0 = performance.now();
      sizeCanvas();
      var px = dpr * renderScale;   // 实际设备像素比（含动态分辨率）
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.setTransform(
        px * cam.k, 0, 0, px * cam.k,
        px * (width / 2 - cam.x * cam.k),
        px * (height / 2 - cam.y * cam.k)
      );
      var halfW = width / (2 * cam.k);
      var halfH = height / (2 * cam.k);
      var minX = cam.x - halfW;
      var maxX = cam.x + halfW;
      var minY = cam.y - halfH;
      var maxY = cam.y + halfH;
      var pad = 40 / cam.k;
      // 连续渐进显示（D-153）：按zoom计算全显/fade的bucket边界
      var zNow = cam.k;
      var fadeLow = zNow - FADE_RANGE + FADE_EPS;   // rv≤此值 → opacity=1
      var fadeHigh = zNow + FADE_EPS;               // rv≤此值 → 开始淡入
      var bFull = Math.floor((fadeLow - REVEAL_MIN) / bucketStep);
      var bFade = Math.floor((fadeHigh - REVEAL_MIN) / bucketStep);
      bFull = Math.max(-1, Math.min(REVEAL_BUCKETS - 1, bFull));
      // bFade下界取0（不再是-1）：bucket 0 放着核心骨架，缩到最小时仍要画它
      bFade = Math.max(0, Math.min(REVEAL_BUCKETS - 1, bFade));
      lastRevealBucket = bFull;
      lastRevealTotal = bFade >= 0 ? cumNodes[bFade] : 0;

      function revealOpacity(n, z) {
        // 节点淡入系数：0=隐藏，1=完全显示（smoothstep；含小hysteresis）
        var t = (z - n.revealZoom + FADE_EPS) / FADE_RANGE;
        if (t <= 0) { return 0; }
        if (t >= 1) { return 1; }
        return t * t * (3 - 2 * t);
      }

      function visible(n) {
        return n.x >= minX - pad && n.x <= maxX + pad &&
          n.y >= minY - pad && n.y <= maxY + pad;
      }

      function inlineEligible(s, t) {
        // 边的任一端点在视口内（含padding）才画
        if (s.x < minX - pad && t.x < minX - pad) { return false; }
        if (s.x > maxX + pad && t.x > maxX + pad) { return false; }
        if (s.y < minY - pad && t.y < minY - pad) { return false; }
        if (s.y > maxY + pad && t.y > maxY + pad) { return false; }
        return true;
      }

      // 低缩放：可见节点（revealZoom已达）直写半分辨率像素缓冲，再GPU放大；
      // 淡入中的节点alpha随fade写入
      lastVisibleNodes = 0;
      lastFadeNodes = 0;
      if (cam.k < IMAGE_DOT_MAX_ZOOM) {
        var dw = Math.max(1, Math.round(width * DOT_SCALE));
        var dh = Math.max(1, Math.round(height * DOT_SCALE));
        if (!dotBuffer || dotW !== dw || dotH !== dh) {
          dotW = dw;
          dotH = dh;
          dotCanvas.width = dw;
          dotCanvas.height = dh;
          dotImage = dotCtx.createImageData(dw, dh);
          dotBuffer = dotImage.data;
        }
        dotBuffer.fill(0);
        var dotBiMax = Math.max(bFull, Math.min(REVEAL_BUCKETS - 1, bFade));
        for (var dotB = 0; dotB <= dotBiMax; dotB++) {
          for (var di = 0; di < nodeBuckets[dotB].length; di++) {
            var dn = nodeBuckets[dotB][di];
            var dop = revealOpacity(dn, zNow);
            if (dop <= 0 || dn.hidden || !visible(dn)) { continue; }
            lastVisibleNodes++;
            if (dop < 1) { lastFadeNodes++; }
            var sx = Math.round(((dn.x - cam.x) * cam.k + width / 2) * DOT_SCALE);
            var sy = Math.round(((dn.y - cam.y) * cam.k + height / 2) * DOT_SCALE);
            if (sx < 0 || sy < 0 || sx >= dotW || sy >= dotH) { continue; }
            var idx = (sy * dotW + sx) * 4;
            dotBuffer[idx] = dn.r;
            dotBuffer[idx + 1] = dn.g;
            dotBuffer[idx + 2] = dn.b;
            dotBuffer[idx + 3] = Math.round(255 * dop);
          }
        }
        dotCtx.putImageData(dotImage, 0, 0);
        ctx.imageSmoothingEnabled = false;
        // 注意：ctx处于世界坐标transform，drawImage目标矩形必须用世界坐标
        // （可见世界范围），不能用设备像素——否则低缩放下会只画到一小块，
        // 全图几乎全白
        ctx.drawImage(
          dotCanvas, 0, 0, dotW, dotH,
          cam.x - width / (2 * cam.k), cam.y - height / (2 * cam.k),
          width / cam.k, height / cam.k
        );
      }

      // 边：只画两端节点都开始出现的边（edgeReveal=max(两端revealZoom)，
      // bucket级淡入，跟随节点渐进显示）
      var selectedActive = selectedId !== null && !!nodeById[selectedId];
      if (cam.k >= EDGE_MIN_ZOOM) {
        var edgeAlpha = Math.min(1, Math.max(0.12, (cam.k - EDGE_MIN_ZOOM) / 0.35));
        var edgeStride = cam.k < 0.1 ? 5 : (cam.k < 0.15 ? 3 : (cam.k < 0.35 ? 2 : 1));
        if (interacting) {
          edgeStride = Math.max(edgeStride, 3);            // 交互期抽稀
        } else if (settle < 0.34) {
          edgeStride = Math.max(edgeStride, 3);            // 收尾期分档补回（T-084）：
        } else if (settle < 0.67) {
          edgeStride = Math.max(edgeStride, 2);            // 直接改透明度会"闪一下"，
        }                                                      // 逐档补边观感更连续
        ctx.lineWidth = 0.8 / cam.k;
        var edgeBiMax = Math.max(-1, Math.min(REVEAL_BUCKETS - 1, bFade));
        if (selectedActive) {
          // 选中态：与选中实体相关的边高亮（全量，不受reveal限制），其余按reveal弱化
          ctx.strokeStyle = 'rgba(120,136,158,0.05)';
          ctx.beginPath();
          for (var eb = 0; eb <= edgeBiMax; eb++) {
            for (var i = 0; i < edgeBuckets[eb].length; i += edgeStride) {
              var e = edgeBuckets[eb][i];
              if (e.hidden) { continue; }
              if (e.source === selectedId || e.target === selectedId) { continue; }
              var s = e.s;
              var t = e.t;
              if (!inlineEligible(s, t)) { continue; }
              ctx.moveTo(s.x, s.y);
              ctx.lineTo(t.x, t.y);
            }
          }
          ctx.stroke();
          ctx.strokeStyle = 'rgba(37,99,235,0.8)';   // 活跃路径：企业蓝
          ctx.lineWidth = 1.3 / cam.k;
          ctx.beginPath();
          for (var i = 0; i < focusEdges.length; i++) {
            var e = focusEdges[i];
            var s = e.s;
            var t = e.t;
            ctx.moveTo(s.x, s.y);
            ctx.lineTo(t.x, t.y);
          }
          ctx.stroke();
          ctx.lineWidth = 0.8 / cam.k;
        } else {
          for (var eb = 0; eb <= edgeBiMax; eb++) {
            var eFade = 1;
            if (eb > bFull) {
              // bucket级淡入：用桶内最小rv近似
              var eT = (zNow - (REVEAL_MIN + eb * bucketStep) + FADE_EPS) / FADE_RANGE;
              eT = Math.max(0, Math.min(1, eT));
              eFade = eT * eT * (3 - 2 * eT);
              if (eFade <= 0.02) { continue; }
            }
            // 普通边：蓝灰细线（AeroLube 式低对比，避免密集边糊住节点）
            ctx.strokeStyle = 'rgba(120,136,158,' + (edgeAlpha * 0.4 * eFade).toFixed(3) + ')';
            ctx.beginPath();
            for (var i = 0; i < edgeBuckets[eb].length; i += edgeStride) {
              var e = edgeBuckets[eb][i];
              var s = e.s;
              var t = e.t;
              if (e.hidden || !inlineEligible(s, t)) { continue; }
              ctx.moveTo(s.x, s.y);
              ctx.lineTo(t.x, t.y);
            }
            ctx.stroke();
          }
        }
      }

      // 节点：全显bucket按族批量（同族一条路径一次fill）、当前fade bucket
      // 逐个smoothstep淡入（opacity+屏幕尺寸同步渐大）；节点屏幕半径有界
      var dotSize = 1.3 / cam.k;
      var otherColor = colors['其他'] || '#9AA3AF';
      var j, n, currentFamily;
      lastMaxScreenR = 0;
      function nodePath(node) {
        var sr = screenRadius(node);
        if (sr > lastMaxScreenR) { lastMaxScreenR = sr; }
        if (sr < 1.6) {
          if (cam.k >= IMAGE_DOT_MAX_ZOOM) {  // 低缩放点已由像素层画过
            ctx.rect(node.x - dotSize / 2, node.y - dotSize / 2, dotSize, dotSize);
          }
        } else {
          var wr = sr / cam.k;
          ctx.moveTo(node.x + wr, node.y);
          ctx.arc(node.x, node.y, wr, 0, Math.PI * 2);
        }
      }
      var dimAlpha = selectedActive ? 0.16 : 1;
      // 节点白描边（AeroLube 节点样式）：同族一条路径先fill再stroke，
      // 描边按**屏幕**恒定1.4px（世界单位需除以zoom），节点因此有干净的边界
      var strokeW = 1.4 / cam.k;
      function strokeBatch() {
        ctx.strokeStyle = '#FFFFFF';
        ctx.lineWidth = strokeW;
        ctx.stroke();
      }
      // 全显bucket（0..bFull-1）：族批量。
      // 放大到"所有节点都已出现"时（z≳2.2）改走单遍 sortedNodes —— 可见集合
      // 本来就是全部节点，60个bucket×6族最多360次fill/stroke可压到6次（D-159）。
      var allRevealed = (fadeLow - REVEAL_MIN) / bucketStep >= REVEAL_BUCKETS;
      var batchCount = allRevealed ? 1 : Math.min(bFull - 1, REVEAL_BUCKETS - 1) + 1;
      for (var nb = 0; nb < batchCount; nb++) {
        var bucketArr = allRevealed ? sortedNodes : nodeBuckets[nb];
        if (!bucketArr.length) { continue; }
        ctx.globalAlpha = dimAlpha;
        currentFamily = null;
        for (j = 0; j < bucketArr.length; j++) {
          n = bucketArr[j];
          if (n.hidden) { continue; }
          if (selectedActive && isFocusNode(n)) { continue; }
          if (n.family !== currentFamily) {
            if (currentFamily !== null) { ctx.fill(); strokeBatch(); }
            ctx.beginPath();
            currentFamily = n.family;
            ctx.fillStyle = colors[n.family] || otherColor;
          }
          if (!visible(n)) { continue; }
          lastVisibleNodes++;
          nodePath(n);
        }
        if (currentFamily !== null) { ctx.fill(); strokeBatch(); }
      }
      // fade bucket（bFull..bFade）：逐个淡入（焦点节点opacity恒1）。
      // 全显时所有节点已在上一遍画完，这里必须整段跳过——否则最后一个小bucket
      // 会被重复绘制一遍（约680个节点×fill+stroke，D-159 实测发现）。
      var fadeBiMin = Math.max(0, bFull);
      // 全显时（上一遍已画完）或极低缩放（点状像素层已覆盖该bucket）都整段跳过
      var fadeBiMax = (allRevealed || cam.k < IMAGE_DOT_MAX_ZOOM)
        ? -1 : Math.min(bFade, REVEAL_BUCKETS - 1);
      for (var nb = fadeBiMin; nb <= fadeBiMax; nb++) {
        var bucketArr = nodeBuckets[nb];
        for (j = 0; j < bucketArr.length; j++) {
          n = bucketArr[j];
          if (n.hidden || !visible(n)) { continue; }
          var op = revealOpacity(n, zNow);
          if (op <= 0) { continue; }
          lastVisibleNodes++;
          if (op < 1) { lastFadeNodes++; }
          var isFocus = selectedActive && isFocusNode(n);
          var alpha = isFocus ? 1 : (selectedActive ? 0.16 : op);
          ctx.globalAlpha = alpha;
          ctx.fillStyle = colors[n.family] || otherColor;
          ctx.beginPath();
          // 淡入期间屏幕尺寸同步从小→正常（position永不改变）
          if (op < 1 && !isFocus) {
            var sr = screenRadius(n) * (0.45 + 0.55 * op);
            var wr = sr / cam.k;
            ctx.moveTo(n.x + wr, n.y);
            ctx.arc(n.x, n.y, wr, 0, Math.PI * 2);
            ctx.fill();
            strokeBatch();
          } else {
            nodePath(n);
            ctx.fill();
            strokeBatch();
          }
        }
      }
      ctx.globalAlpha = 1;
      // 焦点组（选中+邻居，不受reveal限制）：遍历预存数组（D-156，免全量筛选）
      if (selectedActive && focusNodes) {
        for (j = 0; j < focusNodes.length; j++) {
          n = focusNodes[j];
          if (!visible(n)) { continue; }
          ctx.fillStyle = colors[n.family] || otherColor;
          ctx.beginPath();
          nodePath(n);
          ctx.fill();
          strokeBatch();
        }
        var selNode = nodeById[selectedId];
        if (selNode && visible(selNode)) {
          var selR = screenRadius(selNode) / cam.k;
          // 选中：很淡的蓝色halo + 企业蓝外环（AeroLube 选中态）
          ctx.fillStyle = 'rgba(37,99,235,0.18)';
          ctx.beginPath();
          ctx.arc(selNode.x, selNode.y, selR + 4 / cam.k, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = '#2563EB';
          ctx.lineWidth = 2.5 / cam.k;
          ctx.beginPath();
          ctx.arc(selNode.x, selNode.y, selR + 3 / cam.k, 0, Math.PI * 2);
          ctx.stroke();
        }
      }

      // hover节点不受reveal限制：未显示时补画本体
      if (hovered && visible(hovered) && revealOpacity(hovered, zNow) < 1) {
        ctx.fillStyle = colors[hovered.family] || otherColor;
        ctx.beginPath();
        nodePath(hovered);
        ctx.fill();
        strokeBatch();
      }

      if (hovered) {
        ctx.strokeStyle = '#2563EB';
        ctx.lineWidth = 1.6 / cam.k;
        ctx.beginPath();
        ctx.arc(hovered.x, hovered.y,
          screenRadius(hovered) / cam.k + 1.6 / cam.k, 0, Math.PI * 2);
        ctx.stroke();
      }

      // 标签（T-083 重做）：4万节点的图里，只有描边的文字压在密集圆点上根本读不出来，
      // 靠边还会被切断。改成"地图式标签"：
      //   ① 每枚标签画一块白色圆角底片（不透明度0.86）——与节点解耦，任何密度都能读；
      //   ② 碰撞用**整块底片**（实宽+内边距），不再让文字互相压；
      //   ③ 位置夹取进视口（靠边只平移、不切断），完全出视口的才跳过；
      //   ④ 默认视图（fit，约0.2~0.3）就能显示——旧阈值0.6导致"开关开了却一个标签都没有"；
      //   ⑤ 只给"已经真正显示出来"的节点打标签（淡入中的半透明点不标）。
      // 标签用**屏幕坐标**绘制：必须先撤掉世界变换。否则同一组坐标会被
      // (cam.x,cam.y,cam.k) 再变换一次——文字整体平移(宽/2,高/2)并按zoom缩放，
      // 表现为"标签位置不对、全挤在画面一侧、远景小到看不见"（T-083 根因）。
      ctx.setTransform(px, 0, 0, px, 0, 0);
      lastLabelCount = 0;
      lastLabelCandidates = 0;
      if (showLabels && cam.k >= LABEL_MIN_ZOOM) {
        ctx.font = '12px "Segoe UI","Microsoft YaHei",sans-serif';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        // 降载结束后的淡入：标签随 settle 从0到1淡入（T-084）
        if (settle < 1) { ctx.globalAlpha = settle; }
        var gw = Math.max(1, Math.ceil(width / LABEL_CELL));
        var gh = Math.max(1, Math.ceil(height / LABEL_CELL));
        var gridArr = new Uint8Array(gw * gh);
        var candidates = [];
        if (selectedActive) {
          // 选中态：只显示该实体与邻居（+hover）的标签（D-155）——交互/动画期间
          // 也照画：聚焦过程里焦点标签必须可见，否则镜头飞过去却看不见名字（T-084）
          var selNode0 = nodeById[selectedId];
          if (selNode0) { candidates.push(selNode0); }
          if (selectedNeighbors) {
            selectedNeighbors.forEach(function (nid) {
              var nn = nodeById[nid];
              if (nn) { candidates.push(nn); }
            });
          }
        } else if (!interacting) {
          // 视口网格top-k：每格取该格degree最高的k个标签（空间均匀+degree分级+
          // 随放大增多）。k从2起步（配合LABEL_MIN_ZOOM下调，fit视图即有两列标签），
          // 随zoom线性增长到12。
          var kPerCell = Math.min(12, Math.max(2,
            Math.round((zNow - LABEL_MIN_ZOOM) / 0.12) + 1));
          var cellW = width / LABEL_GRID_COLS;
          var cellH = height / LABEL_GRID_ROWS;
          var totalCells = LABEL_GRID_COLS * LABEL_GRID_ROWS;
          var cellTops = [];
          for (var ci = 0; ci < totalCells; ci++) {
            cellTops.push([]);
          }
          // 按 degree 降序遍历（topNodes 已是该序），每格取前 k 个即为精确的
          // "每格degree top-k"，且**所有格子填满即停**（D-159）。
          var cellsFull = 0;
          for (var li = 0; li < topNodes.length && cellsFull < totalCells; li++) {
            var ln0 = topNodes[li];
            if (ln0.hidden || !visible(ln0)) { continue; }
            if (revealOpacity(ln0, zNow) < 0.6) { continue; }  // 只标真正显示出来的节点
            var px0 = (ln0.x - cam.x) * cam.k + width / 2;
            var py0 = (ln0.y - cam.y) * cam.k + height / 2;
            if (px0 < 0 || py0 < 0 || px0 >= width || py0 >= height) { continue; }
            var gcx = Math.min(LABEL_GRID_COLS - 1, Math.max(0, Math.floor(px0 / cellW)));
            var gcy = Math.min(LABEL_GRID_ROWS - 1, Math.max(0, Math.floor(py0 / cellH)));
            var cellTop = cellTops[gcy * LABEL_GRID_COLS + gcx];
            if (cellTop.length >= kPerCell) { continue; }
            cellTop.push(ln0);   // 遍历序即degree降序 ⇒ 每格内天然降序
            if (cellTop.length >= kPerCell) { cellsFull++; }
          }
          cellTops.forEach(function (top) {
            top.forEach(function (n0) { candidates.push(n0); });
          });
        }
        lastLabelCandidates = candidates.length;
        // hover 标签恒显（正常态补进候选；选中态已含）
        if (hovered && candidates.indexOf(hovered) < 0) { candidates.unshift(hovered); }
        for (var li = 0; li < candidates.length; li++) {
          var ln = candidates[li];
          if (!ln) { continue; }
          var isFocusLabel = selectedActive && isFocusNode(ln);
          if (!isFocusLabel && (ln.hidden || !visible(ln))) { continue; }
          if (!isFocusLabel && revealOpacity(ln, zNow) < 0.6) { continue; }
          var text = truncateName(ln.name);
          var sr = screenRadius(ln);
          var px = (ln.x - cam.x) * cam.k + width / 2;
          var py = (ln.y - cam.y) * cam.k + height / 2;
          if (px < -240 || py < -60 || px > width + 240 || py > height + 60) { continue; }
          var textW = ctx.measureText(text).width;
          var boxW = textW + 10;
          var boxH = LABEL_BOX_H;
          // 默认锚在节点上方；夹取进视口（靠边只平移，不切成半截字）
          var cxBox = px;
          var cyBox = py - sr - 4 - boxH / 2;
          cxBox = Math.max(boxW / 2 + 3, Math.min(width - boxW / 2 - 3, cxBox));
          cyBox = Math.max(boxH / 2 + 3, Math.min(height - boxH / 2 - 3, cyBox));
          // 碰撞：整块底片（含内边距）
          var gx0 = Math.max(0, Math.floor((cxBox - boxW / 2) / LABEL_CELL));
          var gx1 = Math.min(gw - 1, Math.floor((cxBox + boxW / 2) / LABEL_CELL));
          var gy0 = Math.max(0, Math.floor((cyBox - boxH / 2) / LABEL_CELL));
          var gy1 = Math.min(gh - 1, Math.floor((cyBox + boxH / 2) / LABEL_CELL));
          var overlap = false;
          for (var gx = gx0; gx <= gx1 && !overlap; gx++) {
            for (var gy = gy0; gy <= gy1; gy++) {
              if (gridArr[gy * gw + gx]) { overlap = true; break; }
            }
          }
          if (overlap) { continue; }
          for (var gx2 = gx0; gx2 <= gx1; gx2++) {
            for (var gy2 = gy0; gy2 <= gy1; gy2++) {
              gridArr[gy2 * gw + gx2] = 1;
            }
          }
          roundRect(ctx, cxBox - boxW / 2, cyBox - boxH / 2, boxW, boxH, 4);
          ctx.fillStyle = 'rgba(255,255,255,0.86)';
          ctx.fill();
          ctx.fillStyle = isFocusLabel ? '#172033' : LABEL_TEXT_COLOR;
          ctx.font = isFocusLabel
            ? '600 12px "Segoe UI","Microsoft YaHei",sans-serif'
            : '12px "Segoe UI","Microsoft YaHei",sans-serif';
          ctx.fillText(text, cxBox, cyBox + 0.5);
          lastLabelCount++;
        }
        if (settle < 1) { ctx.globalAlpha = 1; }   // 还原，避免影响下一帧的节点/边
      }
      drawCalls++;
      var frameMs = performance.now() - t0;
      drawTimeTotal += frameMs;
      autoQuality(performance.now());
    }

    function screenRadius(n) {
      // 节点屏幕半径有界（zoom-aware LOD）：缩小自然变小，放大不超过MAX_SCREEN_R
      return Math.min(n.size * cam.k, MAX_SCREEN_R);
    }

    function revealVisible(n, z) {
      // 节点是否已达出现阈值（含小hysteresis）：只命中已显示或即将显示的节点
      return n.revealZoom <= z + FADE_EPS * 2;
    }

    function isFocusNode(n) {
      return n.id === selectedId ||
        (selectedNeighbors !== null && selectedNeighbors.has(n.id));
    }

    function truncateName(name) {
      if (name.length <= LABEL_MAX_CHARS) { return name; }
      return name.slice(0, LABEL_MAX_CHARS - 1) + '…';
    }

    function hitTest(px, py) {
      var w = screenToWorld(px, py);
      var gx = Math.floor(w[0] / HIT_CELL);
      var gy = Math.floor(w[1] / HIT_CELL);
      var best = null;
      var bestDist = Infinity;
      for (var ox = -1; ox <= 1; ox++) {
        for (var oy = -1; oy <= 1; oy++) {
          var members = hitBuckets[(gx + ox + 4096) * 8192 + (gy + oy + 4096)];
          if (!members) { continue; }
          for (var i = 0; i < members.length; i++) {
            var n = members[i];
            if (n.hidden && n !== hovered) { continue; }
            if (!revealVisible(n, cam.k) && n !== hovered) { continue; }
            var r = n.size + 3 / cam.k;
            var dx = n.x - w[0];
            var dy = n.y - w[1];
            var d = dx * dx + dy * dy;
            if (d <= r * r && d < bestDist) {
              bestDist = d;
              best = n;
            }
          }
        }
      }
      return best;
    }

    function zoomAt(px, py, factor) {
      var w = screenToWorld(px, py);
      cam.k = clampZoom(cam.k * factor);
      cam.x = w[0] - (px - width / 2) / cam.k;
      cam.y = w[1] - (py - height / 2) / cam.k;
      requestDraw();
      if (onZoomChange) { onZoomChange(); }
    }

    function animateTo(targetX, targetY, targetK) {
      // 相机平滑过渡（搜索聚焦/节点定位/打开详情）：easeInOutCubic 约380ms。
      // T-084：旧实现隔帧绘制（30fps视觉）——这正是"动效不丝滑"的来源；
      // 现在**每帧都画**，但动画期间走交互降载（边抽稀、不画标签），
      // 单帧成本很低（实测1~3ms），因此既顺滑又不会掉帧；动画结束再淡入标签。
      var from = { x: cam.x, y: cam.y, k: cam.k };
      var to = { x: targetX, y: targetY, k: clampZoom(targetK) };
      var t0 = performance.now();
      var dur = 380;
      if (animation) { cancelAnimationFrame(animation); }
      interacting = true;   // 动画期间降载（不排 markInteracting 的收尾定时器）
      function step(now) {
        if (disposed) { animation = null; return; }
        var t = Math.min(1, (now - t0) / dur);
        var e = t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
        cam.x = from.x + (to.x - from.x) * e;
        cam.y = from.y + (to.y - from.y) * e;
        cam.k = from.k + (to.k - from.k) * e;
        draw();
        if (t < 1) {
          animation = requestAnimationFrame(step);
        } else {
          animation = null;
          interacting = false;
          startSettle();      // 标签/边淡入，避免"啪"地弹出来
          if (onZoomChange) { onZoomChange(); }
        }
      }
      animation = requestAnimationFrame(step);
    }

    function localPoint(evt) {
      var rect = canvas.getBoundingClientRect();
      return [evt.clientX - rect.left, evt.clientY - rect.top];
    }

    function onPointerDown(evt) {
      var p = localPoint(evt);
      pointer.down = true;
      pointer.moved = false;
      pointer.downX = p[0];
      pointer.downY = p[1];
      pointer.camAtDown = { x: cam.x, y: cam.y };
      try { canvas.setPointerCapture(evt.pointerId); } catch (e) { /* 忽略 */ }
    }

    function onPointerMove(evt) {
      var p = localPoint(evt);
      if (pointer.down) {
        if (Math.abs(p[0] - pointer.downX) + Math.abs(p[1] - pointer.downY) > 3) {
          pointer.moved = true;
        }
        cam.x = pointer.camAtDown.x - (p[0] - pointer.downX) / cam.k;
        cam.y = pointer.camAtDown.y - (p[1] - pointer.downY) / cam.k;
        markInteracting();
        requestDraw();   // 合帧：拖拽期间每帧至多一次全量重绘
        return;
      }
      var node = hitTest(p[0], p[1]);
      if (node !== hovered) {
        hovered = node;
        requestDraw();
        if (node && onNodeHover) { onNodeHover(node.id, evt.clientX, evt.clientY); }
        else if (!node && onNodeLeave) { onNodeLeave(); }
      }
    }

    function onPointerUp(evt) {
      if (!pointer.down) { return; }
      pointer.down = false;
      if (!pointer.moved) {
        var p = localPoint(evt);
        var node = hitTest(p[0], p[1]);
        if (node && onNodeClick) { onNodeClick(node.id); }
      }
    }

    function onWheel(evt) {
      evt.preventDefault();
      var p = localPoint(evt);
      var k = 0.0012 * (0.6 + 0.5 * Math.log1p(cam.k));
      var factor = Math.exp(-evt.deltaY * k);
      markInteracting();
      zoomAt(p[0], p[1], factor);
    }

    function bind() {
      canvas.addEventListener('pointerdown', onPointerDown);
      canvas.addEventListener('pointermove', onPointerMove);
      canvas.addEventListener('pointerup', onPointerUp);
      canvas.addEventListener('pointerleave', function () {
        if (hovered) {
          hovered = null;
          requestDraw();   // 之前不重绘，hover环会残留到下一次绘制
          if (onNodeLeave) { onNodeLeave(); }
        }
      });
      canvas.addEventListener('wheel', onWheel, { passive: false });
    }

    function unbind() {
      canvas.removeEventListener('pointerdown', onPointerDown);
      canvas.removeEventListener('pointermove', onPointerMove);
      canvas.removeEventListener('pointerup', onPointerUp);
      canvas.removeEventListener('wheel', onWheel);
    }

    return {
      lite: true,
      render: function () {
        sizeCanvas();
        bind();
        fit();
        draw();
        startSettle();   // 首屏也淡入标签与边，避免"啪"地出现（T-084）
        return Promise.resolve();
      },
      destroy: function () {
        disposed = true;
        if (animation) { cancelAnimationFrame(animation); animation = null; }
        unbind();
        canvas.remove();
      },
      resize: function () {
        sizeCanvas();
        draw();
      },
      fit: function () {
        fit();
        draw();
      },
      zoomTo: function (z, worldX, worldY) {
        cam.k = clampZoom(z);
        if (worldX != null && worldY != null) {
          cam.x = worldX;
          cam.y = worldY;
        }
        draw();
        if (onZoomChange) { onZoomChange(); }
      },
      // 供外部连续交互（缩放条拖动）声明"正在交互"：期间走降载帧
      startInteracting: markInteracting,
      focusElement: function (id, sx, sy) {
        // 平滑聚焦（D-155）：焦点范围=选中实体+一跳邻居的包围盒，把其**中心**
        // 放到屏幕目标点（默认画布中心；可传sx/sy=去掉抽屉的可视区中心），
        // zoom自适应适配焦点范围（不缩小当前、上限2.5）
        var node = nodeById[id];
        if (!node) { return; }
        var minX = node.x;
        var maxX = node.x;
        var minY = node.y;
        var maxY = node.y;
        if (selectedNeighbors) {
          selectedNeighbors.forEach(function (nid) {
            var nb = nodeById[nid];
            if (!nb) { return; }
            if (nb.x < minX) { minX = nb.x; }
            if (nb.x > maxX) { maxX = nb.x; }
            if (nb.y < minY) { minY = nb.y; }
            if (nb.y > maxY) { maxY = nb.y; }
          });
        }
        var cx = (minX + maxX) / 2;
        var cy = (minY + maxY) / 2;
        var tx = sx != null ? sx : width / 2;
        var ty = sy != null ? sy : height / 2;
        var bw = Math.max(maxX - minX, 240);
        var bh = Math.max(maxY - minY, 160);
        var fitK = Math.min((width - 120) / bw, (height - 120) / bh);
        fitK = Math.max(0.5, Math.min(2.5, fitK));
        var targetK = Math.max(cam.k, fitK);
        var targetX = cx - (tx - width / 2) / targetK;
        var targetY = cy - (ty - height / 2) / targetK;
        animateTo(targetX, targetY, targetK);
      },
      setSelected: function (id) {
        // 选中实体：高亮其一跳邻居与相关边、其余弱化（D-147）
        var node = nodeById[id];
        if (!node) { return; }
        selectedId = id;
        selectedNeighbors = new Set();
        focusEdges = [];
        // 一跳邻居与关联边一次遍历取齐（D-159）：选中态每帧都要画这些边，
        // 旧实现每帧全量扫6万条边筛选，现改为选中时算一次
        edges.forEach(function (e) {
          if (e.source === id) {
            selectedNeighbors.add(e.target);
            focusEdges.push(e);
          } else if (e.target === id) {
            selectedNeighbors.add(e.source);
            focusEdges.push(e);
          }
        });
        focusNodes = [node];
        selectedNeighbors.forEach(function (nid) {
          var nb = nodeById[nid];
          if (nb) { focusNodes.push(nb); }
        });
        draw();
      },
      clearSelected: function () {
        if (selectedId === null) { return; }
        selectedId = null;
        selectedNeighbors = null;
        focusNodes = null;
        focusEdges = [];
        draw();
      },
      getZoom: function () {
        return cam.k;
      },
      getCenter: function () {
        return { x: cam.x, y: cam.y };
      },
      setOptions: function (opts) {
        if (opts && 'showLabels' in opts) {
          showLabels = !!opts.showLabels;
          draw();
        }
      },
      // 增量筛选（T-081）：只翻转 hidden 标记并重绘，实例不重建、视野不重置。
      // spec: {families:{名:true}, relations:{名:true}, countries:{值:true},
      //        statuses:{值:true}, contentOnly:bool}；传 null 表示全部显示。
      setFilter: function (spec) {
        applyFilter(spec);
      },
      getFilterStats: function () {
        return {
          hiddenNodes: lastHiddenNodes, hiddenEdges: lastHiddenEdges,
          visibleNodes: nodes.length - lastHiddenNodes,
          visibleEdges: edges.length - lastHiddenEdges,
        };
      },
      // 手动指定画布分辨率倍率（1=原生；调试/固定画质用）
      setRenderScale: function (scale) {
        var next = Math.max(0.7, Math.min(1, Number(scale) || 1));
        if (Math.abs(next - renderScale) < 0.001) { return renderScale; }
        renderScale = next;
        frameGaps = [];
        sizeCanvas();
        draw();
        return renderScale;
      },
      _debug: function () {
        return {
          width: width, height: height, dpr: dpr,
          cam: { x: cam.x, y: cam.y, k: cam.k },
          nodes: nodes.length, edges: edges.length, disposed: disposed,
          drawCalls: drawCalls,
          avgDrawMs: drawCalls ? +(drawTimeTotal / drawCalls).toFixed(2) : 0,
          bounds: bounds(),
          maxScreenR: +lastMaxScreenR.toFixed(1),
          labelCount: lastLabelCount,
          labelCandidates: lastLabelCandidates,
          revealBucket: lastRevealBucket,
          visibleNodes: lastVisibleNodes,
          fadeNodes: lastFadeNodes,
          revealTotal: lastRevealTotal,
          selected: selectedId,
          interacting: interacting,
          settleAlpha: +settle.toFixed(3),
          fit: lastFit,
          stretch: { sx: +stretch.sx.toFixed(2), sy: +stretch.sy.toFixed(2) },
          revealedExtent: revealedScreenExtent(),
          renderScale: +renderScale.toFixed(3),
          qualityChecks: perfChecks,
          filteredOutNodes: lastHiddenNodes,
          filteredOutEdges: lastHiddenEdges,
        };
      },
    };
  }

  window.MMKG_LiteGraph = { create: create };
})();

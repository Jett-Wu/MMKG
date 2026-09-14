/* MMKG 知识图谱可视化前端（G6 v5.1.1 UMD，无构建工具链）。
 *
 * 数据来源：
 *  - 在线模式：本地服务 /api/*（server.py）
 *  - 静态模式：window.__KG_DATA__（portable/single 导出由 build.py 注入）
 * 两种模式共用本文件；G6 API 均以 vendored 的 g6.min.js 实测字符串为准。
 */
(function () {
  'use strict';

  var STATIC_MODE = typeof window.__KG_DATA__ !== 'undefined';
  var DATA = window.__KG_DATA__ || null;
  var STATIC_KIND = window.__KG_MODE__ || null; // 'portable' | 'single'
  var OVERVIEW_LIMIT = 8000;   // 核心子图：按度数取前8000（用户2026-09-14要求：原600→2000仍太少）

  var FAMILIES = ['组织', '装备', '战术', '任务能力', '战场环境'];
  // 六族 muted 工业色板（同明度同饱和区间，克制风，参照 AeroLube 分类色；D-158）
  var FAMILY_COLORS = {
    '组织': '#3B6FD8', '装备': '#B97836', '战术': '#718E45',
    '任务能力': '#8067C9', '战场环境': '#32988F', '其他': '#98A2B3',
  };
  var ALL_RELATIONS = ['隶属', '装备', '运用', '对抗', '衍生', '承担',
    '研制', '搭载', '部署', '支援', '改编', '指挥', '协同', '具备'];
  // 关系色同样降饱和至工业色带（保留色相身份，供chip/邻居边区分）
  var RELATION_COLORS = {
    '隶属': '#5B74C4', '装备': '#6E9B4E', '运用': '#B08A3E', '对抗': '#B0543F',
    '衍生': '#5A8FA8', '承担': '#4E8A63', '研制': '#A86E4E', '搭载': '#7D6AA8',
    '部署': '#A85C85', '支援': '#5B84B0', '改编': '#A8824E', '指挥': '#8E84B8',
    '协同': '#4E9C9A', '具备': '#8A94AB',
  };
  var STATUSES = ['现役', '已撤销', '已退役'];
  // 国别/状态的完整取值（含"未标注"）：筛选改成"全部选中"作默认，
  // 与领域/关系两组语义一致——勾掉的才不显示（T-081）。
  var COUNTRY_VALUES = ['中国', '美国', '未标注'];
  var STATUS_VALUES = STATUSES.concat(['未标注']);

  var state = {
    stats: null,
    graphData: null,   // 当前模式完整数据（含被筛选隐藏的部分）
    mode: 'all',       // all（全量，默认）| core | neighbors
    labels: true,
    filters: {
      families: FAMILIES.slice(),
      relations: ALL_RELATIONS.slice(),
      countries: COUNTRY_VALUES.slice(),
      statuses: STATUS_VALUES.slice(),
      // 资料完整度（T-081）：默认只显示"有简介或图片"的实体。全量图里42%的
      // 入图实体既无简介也无图片（点开只有"暂无"占位），专家随便一点就撞上；
      // 需要看完整拓扑时切到"全部实体"即可（一个开关，随时可逆）。
      contentOnly: true,
    },
    graph: null,
    nodeMap: null,     // id -> node payload
    edgeMap: null,     // id -> edge payload
    currentDetail: null,
    detailsCache: {},
    searchTimer: null,
    resizeTimer: null,
    lastGraphSize: null,   // 上次适配时的画布尺寸（尺寸明显变化才重新适应，T-089）
    cachedFull: null,  // 全量图数据缓存（避免切换视图重复请求）
    cachedCore: null,  // 核心子图数据缓存
    baseData: null,    // 当前模式的完整数据（筛选从它出发，不被过滤结果覆盖）
    qa: {
      controller: null,
      messages: [],      // 一轮轮问答（含思考过程/来源/错误），面板开关不丢
      usedTokens: 0,     // 最近一次上游 usage.prompt_tokens（上下文圆环用）
      model: 'deepseek-flash',
      effort: 'max',
    },
  };

  function $(id) { return document.getElementById(id); }

  /* ---------- 阶段计时（T-084） ----------
   * 加载卡顿与动效发涩必须能定位到具体阶段，否则只能猜。这里记录：
   *   api:stats / api:graph?mode=* → {网络(到响应头), 解析(JSON.parse)}
   *   lite:create / lite:render    → 自绘引擎构建与首帧
   *   graph:render                 → 整条渲染链路
   * 读取：window.__mmkgState.timings（E2E/诊断用，界面不显示）。 */
  var TIMINGS = {};

  function nowMs() {
    return (window.performance && performance.now) ? performance.now() : Date.now();
  }

  function recordTiming(key, phase, ms) {
    var entry = TIMINGS[key] || (TIMINGS[key] = {});
    entry[phase] = Math.round(ms);
    if (entry[phase] > (entry[phase + 'Max'] || 0)) { entry[phase + 'Max'] = entry[phase]; }
  }

  state.timings = TIMINGS;   // 诊断读取入口：window.__mmkgState.timings
  function esc(text) {
    return String(text == null ? '' : text)
      .replace(/&/g, '&amp;').replace(/</g, '&lt;')
      .replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  }
  function familyColor(family) { return FAMILY_COLORS[family] || '#9AA3AF'; }
  function relationColor(rel) { return RELATION_COLORS[rel] || '#8D98B3'; }
  // G6元素id全局唯一：节点/边都加类型前缀，避免数字id撞车（曾导致getPorts崩溃）
  function nodeKey(id) { return 'node-' + id; }
  function edgeKey(id) { return 'edge-' + id; }

  /* ---------- 数据加载 ---------- */

  function api(path) {
    var t0 = nowMs();
    return fetch(path).then(function (res) {
      if (!res.ok) { throw new Error(path + ' HTTP ' + res.status); }
      var t1 = nowMs();
      recordTiming('api' + path, 'networkMs', t1 - t0);
      return res.json().then(function (json) {
        recordTiming('api' + path, 'parseMs', nowMs() - t1);
        return json;
      });
    });
  }

  function loadStats() {
    var promise = STATIC_MODE ? Promise.resolve(DATA.stats) : api('/api/stats');
    return promise.then(function (stats) {
      state.stats = stats;
      renderStats();
      // 筛选面板的计数取自 baseData（图数据），在数据加载完成后渲染（见 setViewMode）
    });
  }

  function loadGraph(mode) {
    if (STATIC_MODE) {
      if (mode === 'full') { return Promise.resolve(DATA.full); }
      return Promise.resolve(DATA.overview);
    }
    if (mode === 'full') { return api('/api/graph?mode=full'); }
    return api('/api/graph?mode=overview&limit=' + OVERVIEW_LIMIT);
  }

  function loadDetail(id) {
    if (STATIC_MODE) {
      return Promise.resolve(DATA.entities[String(id)] || null);
    }
    if (state.detailsCache[id]) { return Promise.resolve(state.detailsCache[id]); }
    return api('/api/entity/' + id).then(function (detail) {
      state.detailsCache[id] = detail;
      return detail;
    });
  }

  function loadRelationSources(headId, tailId, relation) {
    if (STATIC_MODE) {
      var key = headId + '|' + tailId + '|' + relation;
      return Promise.resolve(DATA.relation_sources[key] || []);
    }
    return api('/api/relation/sources?head=' + headId + '&tail=' + tailId +
      '&relation=' + encodeURIComponent(relation));
  }

  /* ---------- 图渲染 ---------- */

  function destroyGraph() {
    if (state.graph) {
      try {
        if (state.graph.stopLayout) { state.graph.stopLayout(); }
        state.graph.destroy();
      } catch (e) { /* 忽略销毁竞态 */ }
      state.graph = null;
    }
    // G6销毁时会在容器上残留内联样式（如height:0），覆盖CSS的inset:0导致
    // 容器塌陷、下一次渲染画布高度为0——清掉内联尺寸让CSS重新接管
    var el = $('graph');
    ['width', 'height', 'top', 'right', 'bottom', 'left',
     'position', 'overflow'].forEach(function (prop) {
      el.style[prop] = '';
    });
  }

  /** 清空标签浮层（切视图/重建画布时用，避免旧视图的标签残留盖住新图）。
      同时把后备缓冲对齐到容器尺寸：lite 视图不用这个浮层，但若不同步尺寸，
      任何残留像素都会被 CSS 拉伸抹开成一片（T-090）。 */
  function clearLabelOverlay() {
    var overlay = $('label-overlay');
    if (!overlay) { return; }
    var dpr = window.devicePixelRatio || 1;
    var box = $('graph');
    var w = Math.round(box.clientWidth * dpr);
    var h = Math.round(box.clientHeight * dpr);
    if (overlay.width !== w) { overlay.width = w; }
    if (overlay.height !== h) { overlay.height = h; }
    var ctx = overlay.getContext('2d');
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, overlay.width, overlay.height);
  }

  function makeGraph(data, useLayout) {
    destroyGraph();
    // 切视图/重建时先清空标签浮层：G6视图（核心/邻居）的标签画在 #label-overlay 上，
    // lite视图自己在canvas里画标签，不清的话旧视图的标签会留在浮层上盖住新图（T-083）
    clearLabelOverlay();
    var nodeMap = {};
    var nodes = data.nodes.map(function (n) {
      var id = nodeKey(n.id);
      nodeMap[id] = n;
      var style = {
        size: n.size || 10,
        fill: familyColor(n.family),
        stroke: '#ffffff',
        lineWidth: 2,   // 白描边压住分类色（AeroLube 节点样式）
        // 标签不交给G6渲染（其标签层在部分场景不绘制），由#label-overlay自绘
        labelText: '',
      };
      if (n.x != null && n.y != null) { style.x = n.x; style.y = n.y; }
      return { id: id, data: n, style: style };
    });
    var edgeMap = {};
    var edges = data.edges.map(function (e) {
      var id = edgeKey(e.id);
      edgeMap[id] = e;
      return {
        id: id,
        source: nodeKey(e.source),
        target: nodeKey(e.target),
        data: e,
        style: Object.assign(
          { stroke: '#CDD4DE', lineWidth: 1, endArrow: true },
          e.style || {}
        ),
      };
    });
    state.nodeMap = nodeMap;
    state.edgeMap = edgeMap;
    // 服务端已给坐标的图（全量图谱 + 核心子图）统一走自绘canvas渲染器（T-099）：
    // 视口裁剪、按族批量绘制、按需重绘、交互期降载，代价只与**视口内**元素有关。
    // G6 只留给"没有坐标、需要现场跑力导布局、规模很小"的邻居视图——G6 每次渲染
    // 都要遍历整棵显示对象树（@antv/g syncHierarchy，脏矩形渲染默认关闭），
    // 代价随元素数线性增长：实测 2000节点/6662边 空闲就 18ms/帧、缩放 24~160ms/帧
    // （同时期 40141节点/61220边 的自绘引擎稳定 6.1ms/帧）。节点更少反而更卡，
    // 根因就是这个"每元素一个显示对象 + 每帧全树遍历"的渲染模型。
    var hasCoords = data.nodes.length > 0 && data.nodes[0].x != null;
    if (data.mode !== 'neighbors' && hasCoords) {
      var tBuild = nowMs();
      var lite = window.MMKG_LiteGraph.create('graph', {
        // 核心子图与全量图用**同一套度数次级显示**（T-100）：默认视图只画度数最高的
        // 那一批、放大逐个显现。核心子图曾试过"全显8000个"，实测默认视图一次画满
        // 6703 个、近邻间距中位数 5.2 世界单位、93.6% 的节点互相压住（全量图同时只画
        // 1371 个、48.4%）——"画多少"必须和全量图同规则，否则再好的布局也会糊成一团。
        nodes: data.nodes.map(function (n) {
          return {
            id: n.id, x: n.x, y: n.y, size: n.size, family: n.family,
            name: n.name, degree: n.degree, mentionCount: n.mention_count,
            country: n.country, status: n.status,
            // 资料完整度：筛选与"无资料"提示依据（T-081）
            hasContent: n.has_content !== false,
          };
        }),
        edges: data.edges.map(function (e) {
          return { id: e.id, source: e.source, target: e.target, relation: e.relation };
        }),
        colors: FAMILY_COLORS,
        showLabels: state.labels,
        onNodeClick: function (id) { openDrawer(Number(id)); },
        onNodeHover: function (id, clientX, clientY) {
          mouseX = clientX; mouseY = clientY;
          showTooltip('node', nodeKey(id));
        },
        onNodeLeave: hideTooltip,
        onZoomChange: scheduleZoomBar,
      });
      lite.lite = true;
      state.graph = lite;
      recordTiming('lite', 'createMs', nowMs() - tBuild);
      // 新建实例后立刻套用当前筛选（否则重建会短暂显示未筛选的全图）
      lite.setFilter(buildFilterSpec());
      // 抽屉还开着时切视图：把选中态一起带过去。否则详情里显示着某实体、图里却
      // 没有任何高亮（新实例默认无选中），看起来像"选中丢了"（T-101）。
      if (state.currentDetail) { lite.setSelected(state.currentDetail.id); }
      var tRender = nowMs();
      return lite.render().then(function () {
        recordTiming('lite', 'renderMs', nowMs() - tRender);
      });
    }
    var graph = new G6.Graph({
      container: 'graph',
      // 不用autoFit：与d3-force异步布局竞态会导致视野变换为NaN、画布空白；
      // 改在render/布局完成后调用fitView（见下）。
      animation: false,
      data: { nodes: nodes, edges: edges },
      layout: useLayout
        ? { type: 'd3-force', link: { distance: 90 }, collide: { radius: 60 } }
        : undefined,
      // 滚轮缩放由自定义非线性处理接管（见bindWheelZoom），这里不再用zoom-canvas
      behaviors: ['drag-canvas', 'drag-element'],
    });
    graph.on('node:click', function (evt) {
      var node = nodeMap[evt.target.id];
      if (!node) { return; }
      openDrawer(node.id); // openDrawer内部在邻居视图勾选时自动刷新邻居子图
    });
    graph.on('node:pointerenter', function (evt) {
      showTooltip('node', String(evt.target.id));
    });
    graph.on('node:pointerleave', hideTooltip);
    graph.on('edge:pointerenter', function (evt) {
      showTooltip('edge', String(evt.target.id));
    });
    graph.on('edge:pointerleave', hideTooltip);
    // 视口变化（G6的缩放/平移）：合并到下一帧再处理。旧实现在每个
    // aftertransform 事件里直接重画标签浮层（全量排序+碰撞）——滚轮一次
    // 会触发多次，小图因此发涩（T-084）。核心子图已改走自绘引擎，这里只剩
    // 邻居视图（几十个节点）。（T-099）
    var transformRaf = 0;
    graph.on('aftertransform', function () {
      if (transformRaf) { return; }
      transformRaf = requestAnimationFrame(function () {
        transformRaf = 0;
        updateZoomBar();
        redrawLabels();
        clampG6NodeSizes();
      });
    });
    graph.on('afterlayout', function () {
      try { graph.fitView(); } catch (e) { /* 布局中途销毁等竞态忽略 */ }
      clampG6NodeSizes();   // 布局完成后再限一次半径（T-093）
      setTimeout(redrawLabels, 60);
    });
    state.graph = graph;
    return graph.render().then(function () {
      try { graph.fitView(); } catch (e) { /* 首帧位置未就绪时忽略 */ }
      updateZoomBar();
      redrawLabels();
      // 首帧也要限制节点屏幕半径：clampG6NodeSizes 原先只挂在 aftertransform 上，
      // 打开邻居视图（中心实体 size 随度数线性增长）时不缩放就一直是巨大圆（T-093）
      clampG6NodeSizes();
      setTimeout(redrawLabels, 60);
    });
  }

  function renderGraph(data, useLayout) {
    state.graphData = data;
    setStatus('渲染中…');
    var t0 = nowMs();
    return makeGraph(data, useLayout).then(function () {
      recordTiming('graph', 'renderMs', nowMs() - t0);
      setStatus(null);
      updateZoomBar();   // 新实例的相机被 fit 过，缩放条要跟着刷新（T-083）
      state.lastGraphSize = [$('graph').clientWidth, $('graph').clientHeight];
    });
  }

  /* ---------- 筛选（T-081 重做） ---------- */

  /** 把一个值列表转成查表对象；"全选"时返回 null 表示该项不筛（省掉逐节点查表）。 */
  function selectionMap(list, allValues) {
    if (list.length >= allValues.length) { return null; }
    var map = {};
    list.forEach(function (value) { map[value] = true; });
    return map;
  }

  /** 传给渲染引擎的筛选规格（litegraph.setFilter / G6 可见性共用）。 */
  function buildFilterSpec() {
    var f = state.filters;
    return {
      families: selectionMap(f.families, FAMILIES),
      relations: selectionMap(f.relations, ALL_RELATIONS),
      countries: selectionMap(f.countries, COUNTRY_VALUES),
      statuses: selectionMap(f.statuses, STATUS_VALUES),
      contentOnly: !!f.contentOnly,
    };
  }

  /** 单个节点是否通过筛选（G6 小图与统计共用同一口径）。 */
  function nodePassesFilter(n, spec) {
    if (spec.families && !spec.families[n.family]) { return false; }
    if (spec.countries && !spec.countries[n.country || '未标注']) { return false; }
    if (spec.statuses && !spec.statuses[n.status || '未标注']) { return false; }
    if (spec.contentOnly && n.has_content === false) { return false; }
    return true;
  }

  /** 应用筛选：lite 引擎走增量（不重建、不重置视野），G6 小图走元素可见性。 */
  function applyFilters() {
    var spec = buildFilterSpec();
    if (state.mode === 'neighbors') {
      renderFilters();
      return;
    }
    if (state.graph && state.graph.lite) {
      state.graph.setFilter(spec);
      renderStats();
    } else if (state.graph) {
      applyG6Visibility(spec);
      renderStats();
    } else {
      renderFiltered();
    }
    renderFilters();
  }

  /** G6（无坐标数据的兜底路径）：按 id 批量隐藏/显示，不重建实例。
      T-099 起全量图与核心子图都走 lite 的 setFilter 增量筛选，这里是防御性保留。 */
  function applyG6Visibility(spec) {
    var graph = state.graph;
    if (!graph || !state.baseData) { return; }
    var hiddenNodes = [];
    var shownNodes = [];
    var hiddenSet = {};
    state.baseData.nodes.forEach(function (n) {
      var key = nodeKey(n.id);
      if (nodePassesFilter(n, spec)) { shownNodes.push(key); }
      else { hiddenNodes.push(key); hiddenSet[String(n.id)] = true; }
    });
    var hiddenEdges = [];
    var shownEdges = [];
    state.baseData.edges.forEach(function (e) {
      var key = edgeKey(e.id);
      var ok = !hiddenSet[String(e.source)] && !hiddenSet[String(e.target)] &&
        (!spec.relations || !!spec.relations[e.relation]);
      if (ok) { shownEdges.push(key); } else { hiddenEdges.push(key); }
    });
    try {
      if (hiddenNodes.length) { graph.setElementVisibility(hiddenNodes, false, false); }
      if (hiddenEdges.length) { graph.setElementVisibility(hiddenEdges, false, false); }
      if (shownNodes.length) { graph.setElementVisibility(shownNodes, true, false); }
      if (shownEdges.length) { graph.setElementVisibility(shownEdges, true, false); }
    } catch (e) { /* 元素尚未就绪时忽略，下一次切换会补上 */ }
    redrawLabels();
  }

  /* 从 baseData（完整数据）出发渲染当前视图。
     自绘引擎（全量/核心子图）持有**完整数据**、筛选交给 setFilter 增量处理，
     这样切换筛选既不重建也不丢数据（"取消再选中回不来"由此根治，T-081/T-099）；
     只有"没有坐标"的数据（邻居视图等）才过滤出可见子集交给 G6 现场力导布局。 */
  function renderFiltered() {
    if (!state.baseData || state.mode === 'neighbors') { return; }
    var spec = buildFilterSpec();
    var hasCoords = state.baseData.nodes.length > 0 &&
      state.baseData.nodes[0].x != null;
    if (hasCoords) {
      // 统计卡片必须等 state.graphData 换成新数据之后再刷新（否则会显示上一个视图
      // 的数量——切回全量图时"实体数量"还停在核心子图的1831，T-083）
      return renderGraph(state.baseData, false).then(function () {
        renderStats();
      });
    }
    var visible = {};
    state.baseData.nodes.forEach(function (n) {
      if (nodePassesFilter(n, spec)) { visible[String(n.id)] = true; }
    });
    var nodes = state.baseData.nodes.filter(function (n) {
      return visible[String(n.id)];
    });
    var edges = state.baseData.edges.filter(function (e) {
      return visible[String(e.source)] && visible[String(e.target)] &&
        (!spec.relations || !!spec.relations[e.relation]);
    });
    var data = {
      mode: state.baseData.mode, nodes: nodes, edges: edges,
      total_nodes: state.baseData.total_nodes, total_edges: state.baseData.total_edges,
    };
    // 走到这里的都是"没有服务端坐标"的数据：由 G6 现场跑力导布局
    var promise = renderGraph(data, true);
    renderStats(); // 右上角数量随当前图联动
    return promise;
  }

  function buildNeighborsData(detail) {
    var nodes = [{ id: detail.id, data: centerNode(detail) }];
    var seen = {};
    seen[detail.id] = true;
    var edges = detail.neighbors.map(function (nb, i) {
      if (!seen[nb.id]) {
        seen[nb.id] = true;
        nodes.push({ id: nb.id, data: neighborNode(nb) });
      }
      var out = nb.direction === 'out';
      return {
        id: 'neighbor-' + i,
        source: out ? detail.id : nb.id,
        target: out ? nb.id : detail.id,
        data: { id: i, source: out ? detail.id : nb.id, target: out ? nb.id : detail.id,
                relation: nb.relation, source_count: nb.source_count },
        style: { stroke: relationColor(nb.relation), lineWidth: 1.6, endArrow: true },
      };
    });
    return { mode: 'neighbors', total_nodes: nodes.length, total_edges: edges.length,
             nodes: nodes.map(function (n) { return n.data; }), edges: edges };
  }

  /* 视图：all=全量（默认）| core=核心子图 | neighbors=邻居视图（单选组）
     失败处理（T-101）：进视图前先记下当前视图，任何一步（取数/渲染）失败都退回
     上一个视图并说明原因——否则 mode、单选钮、graphData 三者会错位，而且
     "加载核心子图…"会永久挂在状态条上。 */
  function setViewMode(mode) {
    var previousMode = state.mode;
    var previousData = state.baseData;
    function failView(error) {
      var reason = humanError(error);
      state.mode = previousMode;
      state.baseData = previousData;
      $('mode-all').checked = previousMode === 'all';
      $('mode-core').checked = previousMode === 'core';
      $('mode-neighbors').checked = previousMode === 'neighbors';
      setStatusOnce('加载失败：' + reason + '（已停留在上一个视图）');
      // 失败若发生在渲染中途，旧图已被销毁——把上一个视图重画出来，别留一张空画布
      if (!state.graph && previousData) {
        try { renderGraph(previousData, false); } catch (e) { /* 忽略 */ }
      }
    }
    state.mode = mode;
    $('mode-all').checked = mode === 'all';
    $('mode-core').checked = mode === 'core';
    $('mode-neighbors').checked = mode === 'neighbors';
    if (mode === 'neighbors') {
      var detail = state.currentDetail;
      if (!detail) {
        $('mode-neighbors').checked = false;
        return setViewMode('all');
      }
      state.baseData = buildNeighborsData(detail);
      renderFilters();
      return renderGraph(state.baseData, true).then(renderStats).catch(failView);
    }
    if (mode === 'core') {
      setStatus('加载核心子图…');
      var corePromise = state.cachedCore
        ? Promise.resolve(state.cachedCore) : loadGraph('overview');
      return corePromise.then(function (data) {
        state.cachedCore = data;
        state.baseData = data;
        state.labels = true;
        $('show-labels').checked = true;
        // 侧栏文案跟随实际数据：在线默认"度数前8000"，静态导出（portable/single）
        // 的 limit 由 build 参数决定，写死数字会说谎
        var desc = $('mode-core-desc');
        if (desc && data && data.limit) { desc.textContent = '度数前' + data.limit; }
        renderFilters();
        return renderFiltered();
      }).catch(failView);
    }
    // all（默认）
    setStatus('加载全量图谱…');
    var fullPromise = state.cachedFull
      ? Promise.resolve(state.cachedFull) : loadGraph('full');
    return fullPromise.then(function (data) {
      if (!data) {
        // single演示版无全量数据：改用核心子图数据并锁定视图选项
        var fallback = state.cachedCore
          ? Promise.resolve(state.cachedCore) : loadGraph('overview');
        return fallback.then(function (coreData) {
          state.cachedCore = coreData;
          state.baseData = coreData;
          $('mode-core').disabled = true;
          $('mode-core').title = 'single演示版仅含核心子图数据';
          // 侧栏文案如实反映数据规模（单文件演示版可能是前600/前2000）
          var coreDesc = $('mode-core-desc');
          if (coreDesc && coreData && coreData.limit) {
            coreDesc.textContent = '度数前' + coreData.limit;
          }
          state.labels = true;
          $('show-labels').checked = true;
          renderFilters();
          return renderGraph(coreData, true).then(renderStats);
        });
      }
      state.cachedFull = data;
      state.baseData = data;
      state.labels = true;   // 默认打开节点标签（用户要求；大图低缩放时lite自动隐藏）
      $('show-labels').checked = true;
      renderFilters();
      return renderFiltered();
    }).catch(failView);
  }

  function centerNode(detail) {
    return {
      id: detail.id, name: detail.name, family: detail.family, type: detail.type,
      country: detail.country, status: detail.status, degree: detail.degree,
      mention_count: detail.mention_count, has_image: !!detail.image,
      // 世界尺寸上限 14（T-095）：邻居视图首帧按这个尺寸画出来，限幅（12/zoom）是
      // 之后才生效的；上限设成接近限幅后的量级，切换瞬间就不会"闪出巨无霸"
      size: Math.min(14, Math.max(10, 8 + detail.degree * 1.5)),
    };
  }

  function neighborNode(nb) {
    return {
      id: nb.id, name: nb.name, family: nb.family, type: nb.type,
      country: nb.country, status: nb.status, degree: nb.degree,
      mention_count: nb.mention_count, has_image: nb.has_image,
      // 同上：邻居节点世界尺寸上限 13（中心实体略大，保留一点层次）
      size: Math.min(13, Math.max(8, 6 + nb.degree)),
    };
  }

  /* ---------- 筛选面板（T-081 重做，T-082 精简） ----------
   * 统一为"勾选=显示"：勾上的才在图里；未勾的用虚线+灰底表示被关掉。
   * 只有"领域"显示数量（用户要求），其余组只给名称与"全选"（T-092：去掉清空）；
   * 面板不再有"当前在图里多少实体"摘要与"资料完整度"分区。 */

  var FILTER_GROUPS = [
    { key: 'families', container: 'family-filters', values: FAMILIES, colorOf: familyColor, counts: true },
    { key: 'relations', container: 'relation-filters', values: ALL_RELATIONS, colorOf: relationColor, counts: false },
    { key: 'countries', container: 'country-filters', values: COUNTRY_VALUES, colorOf: null, counts: false },
    { key: 'statuses', container: 'status-filters', values: STATUS_VALUES, colorOf: null, counts: false },
  ];

  /** "领域"芯片上的数量：用**库口径**（stats.by_family，与顶栏"实体数量"同源），
      不是"当前图里的节点数"——否则两者对不上（T-082）。 */
  function filterCounts() {
    var byFamily = (state.stats && state.stats.by_family) || {};
    return { families: byFamily };
  }

  function renderFilters() {
    var counts = filterCounts();
    FILTER_GROUPS.forEach(function (group) {
      var container = $(group.container);
      if (!container) { return; }
      var selected = state.filters[group.key];
      var head = container.parentNode.querySelector(
        '.group-head[data-group="' + group.key + '"]');
      if (head) {
        var toggle = head.querySelector('.group-toggle');
        if (toggle) {
          // 只保留"全选"这一个非破坏性操作（T-092）：筛选是"勾选=显示"，
          // "清空"会把整类节点从图里抹掉、没有任何使用场景（用户否掉）。
          // 该组已经全部勾选时按钮直接隐藏——没有可执行的动作。
          toggle.textContent = '全选';
          toggle.hidden = selected.length >= group.values.length;
        }
      }
      container.innerHTML = '';
      group.values.forEach(function (value) {
        var chip = document.createElement('span');
        var on = selected.indexOf(value) >= 0;
        chip.className = 'chip' + (on ? ' on' : '');
        chip.setAttribute('data-value', value);
        chip.title = on ? '点击隐藏这类实体' : '点击显示这类实体';
        var dot = group.colorOf
          ? '<span class="dot" style="background:' + group.colorOf(value) + '"></span>'
          : '';
        var num = group.counts
          ? '<span class="chip-num">' + (counts[group.key][value] || 0) + '</span>'
          : '';
        // 不再画勾选标记（T-088）：选中=白底+彩点+深字，未选=灰底虚线+暗字+灰点，
        // 亮度对比已经足够，多一个✓反而是噪音
        chip.innerHTML = dot + '<span class="chip-label">' + esc(value) + '</span>' + num;
        chip.addEventListener('click', function () {
          var list = state.filters[group.key];
          var index = list.indexOf(value);
          if (index >= 0) { list.splice(index, 1); } else { list.push(value); }
          applyFilters();
        });
        container.appendChild(chip);
      });
    });
    var reset = $('reset-filters');
    if (reset) {
      reset.classList.toggle('active', filtersActive() || !state.filters.contentOnly);
    }
    renderContentSwitch();
  }

  /** "只看有资料"开关（放在"视图"面板，与节点标签同级）：默认开启。
      全量图里约四成实体既无简介也无图片，点开只有占位；关掉开关即看完整拓扑。 */
  function renderContentSwitch() {
    var box = $('only-content');
    if (box) { box.checked = !!state.filters.contentOnly; }
  }

  function bindGroupButtons() {
    Array.prototype.forEach.call(document.querySelectorAll('.group-head .group-toggle'),
      function (button) {
        button.addEventListener('click', function () {
          var key = button.getAttribute('data-group');
          var group = FILTER_GROUPS.filter(function (item) { return item.key === key; })[0];
          if (!group) { return; }
          var full = state.filters[key].length >= group.values.length;
          state.filters[key] = group.values.slice();   // 只做全选（不再支持清空，T-092）
          if (full) { return; }
          applyFilters();
        });
      });
  }

  function bindFilters() {
    bindGroupButtons();
    $('reset-filters').addEventListener('click', function () {
      state.filters.families = FAMILIES.slice();
      state.filters.relations = ALL_RELATIONS.slice();
      state.filters.countries = COUNTRY_VALUES.slice();
      state.filters.statuses = STATUS_VALUES.slice();
      state.filters.contentOnly = true;
      applyFilters();
    });
    $('show-labels').addEventListener('change', function () {
      state.labels = $('show-labels').checked;
      if (state.graph && state.graph.lite) {
        state.graph.setOptions({ showLabels: state.labels });
      } else {
        redrawLabels(); // 标签浮层自绘，开关不重建视图、不重置缩放
      }
    });
    $('only-content').addEventListener('change', function () {
      state.filters.contentOnly = $('only-content').checked;
      applyFilters();
    });
  }

  /* 图例（左下角卡片）：领域色点两列 + 关系连线说明（AeroLube 式紧凑图例，D-158） */
  function renderLegend() {
    var box = $('legend');
    var items = FAMILIES.concat(['其他']).map(function (family) {
      return '<span class="legend-item"><span class="legend-dot" style="background:' +
        familyColor(family) + '"></span>' + esc(family) + '</span>';
    });
    items.push('<span class="legend-sep"><span class="legend-line"></span>关系连线（悬停查看）</span>');
    box.innerHTML = items.join('');
    box.classList.remove('hidden');
  }

  function renderStats() {
    var stats = state.stats;
    if (!stats) { return; }
    var g = state.graphData;
    var filtered = filtersActive();
    var showFull = !filtered && (!g || g.mode === 'full');
    var entities;
    var relations;
    var images;
    var videos;
    var audios;
    if (showFull) {
      // 无筛选的全量视图：显示全量统计（含未入图的孤立实体）——T-082 的"库口径"，
      // 与左侧"领域"芯片的数量同源
      entities = stats.merged_entities;
      relations = stats.merged_relations;
      images = stats.entities_with_image;
      videos = stats.video_count != null ? stats.video_count : 0;
      audios = stats.audio_count != null ? stats.audio_count : 0;
    } else {
      // 有筛选或核心/邻居视图：数量对应当前**视图规模**（图里加载了多少），
      // 不是"筛选后还剩多少"——芯片筛选只改变可见性，不动这里的数字（T-101 实测确认；
      // 想知道筛选后可见多少，看芯片/图本身即可）
      entities = g ? g.nodes.length : 0;
      relations = g ? g.edges.length : 0;
      images = g ? g.nodes.filter(function (n) { return n.has_image; }).length : 0;
      videos = g ? g.nodes.filter(function (n) { return n.has_video; }).length : 0;
      audios = g ? g.nodes.filter(function (n) { return n.has_audio; }).length : 0;
    }
    var cards = [
      ['实体数量', entities],
      ['关系数量', relations],
      ['图片数量', images],
      ['视频数量', videos],
      ['音频数量', audios],
    ];
    $('stats-row').innerHTML = cards.map(function (card) {
      return '<div class="stat-card"><div class="num">' + esc(card[1]) +
        '</div><div class="label">' + esc(card[0]) + '</div></div>';
    }).join('');
  }

  function filtersActive() {
    var f = state.filters;
    return f.families.length < FAMILIES.length ||
      f.relations.length < ALL_RELATIONS.length ||
      f.countries.length < COUNTRY_VALUES.length ||
      f.statuses.length < STATUS_VALUES.length;
  }

  /* ---------- 搜索 ---------- */

  function localSearch(query) {
    var needle = String(query).trim().toLowerCase();
    var results = [];
    var seen = {};
    Object.keys(DATA.entities).forEach(function (id) {
      var detail = DATA.entities[id];
      var names = [detail.name].concat(detail.aliases || []);
      if (names.some(function (name) {
        return String(name).toLowerCase().indexOf(needle) >= 0;
      })) {
        if (seen[detail.id]) { return; }
        seen[detail.id] = true;
        results.push(detail);
      }
    });
    results.sort(function (a, b) { return b.mention_count - a.mention_count; });
    return results.slice(0, 100);
  }

  function doSearch(query) {
    if (!query || !query.trim()) { hideSearchResults(); return; }
    var promise = STATIC_MODE
      ? Promise.resolve(localSearch(query))
      : api('/api/search?q=' + encodeURIComponent(query));
    promise.then(function (results) {
      renderSearchResults(results);
    }).catch(function () { hideSearchResults(); });
  }

  function renderSearchResults(results) {
    var box = $('search-results');
    if (!results.length) {
      box.innerHTML = '<div class="search-item">无匹配实体</div>';
      box.classList.remove('hidden');
      return;
    }
    box.innerHTML = results.map(function (item) {
      return '<div class="search-item" data-id="' + item.id + '">' +
        '<span class="dot" style="background:' + familyColor(item.family) + '"></span>' +
        '<span class="name">' + esc(item.name) + '</span>' +
        (item.has_content === false ? '<span class="no-content">无资料</span>' : '') +
        '<span class="meta">' + esc(item.type) +
        (item.country ? ' · ' + esc(item.country) : '') + '</span></div>';
    }).join('');
    Array.prototype.forEach.call(box.querySelectorAll('.search-item'), function (row) {
      row.addEventListener('click', function () {
        hideSearchResults();
        openDrawer(Number(row.getAttribute('data-id')));
      });
    });
    box.classList.remove('hidden');
  }

  function hideSearchResults() {
    $('search-results').classList.add('hidden');
  }

  /* ---------- 详情抽屉 ---------- */

  /** 抽屉宽度（用于算"去掉抽屉后的可视区中心"）。隐藏时 getBoundingClientRect 为0，
      但 computed width 仍是 500px，所以能提前拿到——这样打开详情只需**一次**
      相机动画（旧实现先居中、详情到达后再修正，看起来会"顿一下"，T-084）。 */
  function drawerWidth() {
    var drawer = $('drawer');
    var box = drawer.getBoundingClientRect();
    if (box.width > 0) { return box.width; }
    var parsed = parseFloat(window.getComputedStyle(drawer).width);
    return isFinite(parsed) && parsed > 0 ? parsed : 500;
  }

  /** 让"实体+一跳邻居"居中于去掉抽屉后的可视区（lite 引擎）。 */
  function focusEntityLite(id) {
    var graphEl = $('graph');
    var visibleWidth = Math.max(200, graphEl.clientWidth - drawerWidth());
    state.graph.focusElement(id, visibleWidth / 2, graphEl.clientHeight / 2);
  }

  function openDrawer(id) {
    // 立即视觉反馈（D-156）：先高亮+聚焦（详情异步加载），再开抽屉
    if (state.graph && state.graph.lite) {
      state.graph.setSelected(id);
      focusEntityLite(id);
    }
    return loadDetail(id).then(function (detail) {
      if (!detail) { return; }
      state.currentDetail = detail;
      $('mode-neighbors').disabled = false; // 选中过实体后邻居视图可选
      renderDrawer(detail);
      if (state.graph && !state.graph.lite && state.nodeMap[nodeKey(id)]) {
        state.graph.focusElement(nodeKey(id));
      }
      // 邻居视图模式下：打开新实体详情即刷新邻居子图
      if (state.mode === 'neighbors') { setViewMode('neighbors'); }
    }).catch(function (error) {
      // 详情接口失败（服务未启动/库被锁/实体不存在）必须有反馈：旧实现没有 catch，
      // 表现为"点了节点只有高亮、抽屉永远不出现"，用户只能猜（T-101 实测）。
      if (state.graph && state.graph.lite) { state.graph.clearSelected(); }
      setStatusOnce('详情加载失败：' + humanError(error));
    });
  }

  /** 抽屉开合时让问答面板让位（避免两块浮层叠在一起，T-091）。 */
  function syncQaShift() {
    var drawerOpen = !$('drawer').classList.contains('hidden');
    $('qa-panel').classList.toggle('shift-left', drawerOpen);
    $('qa-fab').classList.toggle('shift-left', drawerOpen);
  }

  function renderDrawer(detail) {
    var drawer = $('drawer');
    drawer.classList.remove('hidden');
    syncQaShift();
    var hasContent = detail.has_content !== false;
    var rows = [
      '<button class="close-btn" id="drawer-close">×</button>',
      '<h2>' + esc(detail.name) + '</h2>',
      '<div>',
      '<span class="badge family" style="background:' + familyColor(detail.family) + '">' +
        esc(detail.family) + '</span>',
      '<span class="badge">' + esc(detail.type) + '</span>',
      detail.country ? '<span class="badge">' + esc(detail.country) + '</span>' : '',
      detail.status ? '<span class="badge status-' + esc(detail.status) + '">' +
        esc(detail.status) + '</span>' : '',
      // 无资料标记（T-081）：让专家一眼知道"这个实体只有关系数据"
      hasContent ? '' : '<span class="badge badge-empty" title="该实体暂无简介与图片，' +
        '只有关系与来源">无资料</span>',
      detail.qid
        ? '<a class="badge qid" target="_blank" href="https://www.wikidata.org/wiki/' +
          esc(detail.qid) + '">' + esc(detail.qid) + ' ↗</a>'
        : '',
      '</div>',
      '<div style="font-size:12px;color:var(--text-soft);margin-top:6px">' +
        '被提及 ' + detail.mention_count + ' 次 · 关系度数 ' + detail.degree +
        (detail.aliases && detail.aliases.length
          ? ' · 别名：' + esc(detail.aliases.join('、')) : '') + '</div>',
    ];

    // 无资料实体：不写解释、不堆"暂无"占位——标题旁的"无资料"标记已经说明，
    // 直接给真正有用的关系与来源（T-082）
    if (hasContent) {
      rows.push('<section><h3>简介</h3><div class="desc">' +
        esc(detail.description || '（无简介）') + '</div></section>');
    }

    var attributes = detail.attributes || {};
    var keys = Object.keys(attributes);
    if (keys.length) {
      rows.push('<section><h3>属性</h3><table class="attr-table">');
      keys.forEach(function (key) {
        rows.push('<tr><td>' + esc(key) + '</td><td>' + esc(attributes[key]) + '</td></tr>');
      });
      rows.push('</table></section>');
    }

    // 图片：有才画整节（无资料实体上面已经解释过，不再重复"暂无图片"）
    if (detail.image && detail.image.url) {
      rows.push('<section><h3>代表图片</h3>');
      rows.push('<img class="entity-image" src="' + esc(detail.image.url) + '" alt="' +
        esc(detail.name) + '">');
      if (detail.image.caption) {
        rows.push('<div class="media-empty">' + esc(detail.image.caption) + '</div>');
      }
      rows.push('</section>');
    }

    // 视频/音频：**只在真有数据时**才出现整节（原来恒显示"暂无…"占位，
    // 用户反馈点开全是"暂无"，观感极差；T-081）
    if (detail.video && detail.video.length) {
      rows.push(mediaSection('视频资料', detail.video, 'video'));
    }
    if (detail.audio && detail.audio.length) {
      rows.push(mediaSection('音频资料', detail.audio, 'audio'));
    }

    // 来源文章（固定revision溯源）
    rows.push('<section><h3>来源文章（' + detail.sources.length + '）</h3><ul class="source-list">');
    if (!detail.sources.length) {
      rows.push('<li class="media-empty">暂无来源记录</li>');
    }
    detail.sources.forEach(function (source) {
      var title = esc(source.title);
      var rev = source.revision ? ' <span class="rev">（rev ' + source.revision + '）</span>' : '';
      rows.push('<li>' + (source.url
        ? '<a target="_blank" href="' + esc(source.url) + '">' + title + '</a>'
        : title) + rev + '</li>');
    });
    rows.push('</ul></section>');

    // 邻居关系
    rows.push('<section><h3>邻居关系（' + detail.neighbors.length + '）</h3>');
    rows.push('<div class="neighbor-list" id="neighbor-list">');
    if (!detail.neighbors.length) {
      rows.push('<div class="media-empty">无关系</div>');
    }
    rows.push('</div></section>');

    drawer.innerHTML = rows.join('');
    $('drawer-close').addEventListener('click', function () {
      drawer.classList.add('hidden');
      syncQaShift();
      // 关闭抽屉即清除选中高亮，恢复全量图正常视觉
      if (state.graph && state.graph.lite) { state.graph.clearSelected(); }
    });

    var neighborList = $('neighbor-list');
    detail.neighbors.forEach(function (nb) {
      var row = document.createElement('div');
      row.className = 'neighbor-item';
      var arrow = nb.direction === 'out' ? '→' : '←';
      row.innerHTML =
        '<span class="arrow">' + arrow + '</span>' +
        '<span class="dot" style="background:' + familyColor(nb.family) + '"></span>' +
        '<span class="n-name">' + esc(nb.name) + '</span>' +
        '<span class="relation-chip" style="background:' + relationColor(nb.relation) + '">' +
          esc(nb.relation) + '</span>' +
        '<span class="n-meta">提及 ' + nb.mention_count + ' 次<br>度数 ' + nb.degree +
          '</span>';
      row.addEventListener('click', function (evt) {
        if (evt.target.classList.contains('src-btn') ||
            evt.target.closest('.rel-sources')) { return; }
        openDrawer(nb.id);
      });
      neighborList.appendChild(row);
      var srcBtn = document.createElement('button');
      srcBtn.className = 'src-btn';
      srcBtn.textContent = '溯源';
      srcBtn.addEventListener('click', function (evt) {
        evt.stopPropagation();
        toggleRelationSources(row, detail, nb);
      });
      row.querySelector('.n-meta').before(srcBtn);
    });
  }

  function mediaSection(title, items, kind) {
    var html = '<section><h3>' + title + '</h3>';
    if (!items || !items.length) {
      html += '<div class="media-empty">暂无' + title + '</div>';
    } else {
      items.forEach(function (item) {
        if (kind === 'video') {
          html += '<video controls class="entity-image" src="' + esc(item.url) + '"></video>';
        } else {
          html += '<audio controls src="' + esc(item.url) + '"></audio>';
        }
      });
    }
    return html + '</section>';
  }

  /** 行内"溯源"：展开/收起该邻居关系在原始文章中的出处（T-101）。
      每一行只认**自己后面紧跟的那个来源块**：旧实现在父容器里 querySelector('.rel-sources')，
      展开 B 行会把 A 行已展开的块删掉；而且函数名/toggle 语义靠的 `[data-row]` 属性从未写入，
      "再点一次收起"其实一直没生效（死代码）。 */
  function toggleRelationSources(row, detail, nb) {
    var own = row.nextElementSibling;
    if (own && own.classList && own.classList.contains('rel-sources')) {
      own.remove();          // 再点一次：收起
      return;
    }
    var headId = nb.direction === 'out' ? detail.id : nb.id;
    var tailId = nb.direction === 'out' ? nb.id : detail.id;
    function showBlock(text) {
      var box = document.createElement('div');
      box.className = 'rel-sources';
      if (text !== null) {
        box.textContent = text;
      } else {
        box.innerHTML = '检索中…';
      }
      row.after(box);
      return box;
    }
    var placeholder = showBlock(null);
    loadRelationSources(headId, tailId, nb.relation).then(function (sources) {
      if (placeholder.parentNode) { placeholder.remove(); }
      var box = showBlock('');
      if (!sources.length) {
        box.textContent = '暂无来源记录';
      } else {
        box.innerHTML = sources.map(function (source) {
          var title = esc(source.title);
          return (source.url
            ? '<a target="_blank" href="' + esc(source.url) + '">' + title + '</a>'
            : title) + (source.revision ? '（rev ' + source.revision + '）' : '');
        }).join('；');
      }
    }).catch(function (error) {
      // 来源接口失败也要给反馈，不能点了没反应（T-101）
      if (placeholder.parentNode) { placeholder.remove(); }
      showBlock('来源加载失败：' + humanError(error));
    });
  }

  /* ---------- 提示与状态 ---------- */

  var mouseX = 0;
  var mouseY = 0;
  document.addEventListener('mousemove', function (evt) {
    mouseX = evt.clientX;
    mouseY = evt.clientY;
  });

  function showTooltip(kind, id) {
    var box = $('tooltip');
    if (kind === 'node') {
      var n = state.nodeMap[id];
      if (!n) { return; }
      box.innerHTML =
        '<b>' + esc(n.name) + '</b><br>' + esc(n.type) + '<br>度数 ' + n.degree +
        ' · 提及 ' + n.mention_count +
        (n.country ? ' · ' + esc(n.country) : '') +
        (n.status ? ' · ' + esc(n.status) : '') +
        // 悬停就能看出"这个点开没有资料"（T-081）
        (n.has_content === false ? '<br><span class="tip-empty">无简介与图片（仅有关系数据）</span>' : '');
    } else {
      var e = state.edgeMap[id];
      if (!e) { return; }
      var head = state.nodeMap[nodeKey(e.source)];
      var tail = state.nodeMap[nodeKey(e.target)];
      box.innerHTML =
        '<b>' + esc(e.relation) + '</b><br>' +
        esc(head ? head.name : e.source) + ' → ' + esc(tail ? tail.name : e.target) +
        '<br>来源计数 ' + e.source_count;
    }
    box.style.left = (mouseX + 14) + 'px';
    box.style.top = (mouseY + 14) + 'px';
    box.classList.remove('hidden');
  }

  function hideTooltip() {
    $('tooltip').classList.add('hidden');
  }

  function setStatus(text) {
    var box = $('status');
    if (text) {
      box.textContent = text;
      box.classList.remove('hidden');
    } else {
      box.classList.add('hidden');
    }
  }

  /* 失败提示会停留一会儿再自动消失（成功路径仍由 setStatus(null) 立即清掉）。
     旧实现里"加载失败"没有任何出口：切视图失败时状态条会永久停在"加载核心子图…"，
     看起来像卡死（T-101 故障注入实测）。 */
  var statusTimer = 0;
  function setStatusOnce(text, ms) {
    setStatus(text);
    clearTimeout(statusTimer);
    statusTimer = setTimeout(function () { setStatus(null); }, ms || 6000);
  }

  /** 把浏览器/接口的英文错误翻成能指导下一步动作的中文（T-101）。 */
  function humanError(error) {
    var reason = (error && error.message) ? String(error.message) : String(error);
    if (/failed to fetch|networkerror|load failed|network request failed/i.test(reason)) {
      return '无法连接本地服务（请确认 python kg_visualization/run.py serve 正在运行）';
    }
    return reason;
  }

  /* ---------- 图谱问答（T-082：交互对齐 AeroLube 的问答面板） ----------
   * 会话模型：state.qa.messages 是一轮轮的 {question, answer, reasoning, thinkingMs,
   * entities, sources, error}；渲染只做两件事——整表渲染（首屏/删除/编辑后）与
   * 当前回答的增量更新（流式 token 直接改文本节点，不重建整棵 DOM）。
   * 小设计：思考过程折叠+计时、悬停 复制/编辑重发/删除这一轮、新建会话（二次确认）、
   * 上下文圆环（usage.prompt_tokens 换算）、空态示例问题、圆形发送/停止键。 */

  var QA_STAGES = {
    recognizing: '正在识别问题…',
    retrieving: '正在检索图谱…',
    answering: '正在生成回答…',
  };
  var QA_CONTEXT_WINDOW = 128000;   // 模型上下文窗口（用于圆环百分比）
  var QA_SUGGESTIONS = [
    '99式主战坦克的主要武器是什么？',
    '陆军合成旅一般下辖哪些单位？',
    '中国和美国的步兵战车有哪些代表性型号？',
  ];

  /** 模型显示名：接口只认 deepseek-flash，界面给人看的是 V4.1 Flash（不显示推理档）。 */
  function qaModelLabel(model) {
    return model === 'deepseek-v4-pro' ? 'DeepSeek V4 Pro' : 'DeepSeek V4.1 Flash';
  }

  function setQaStatus(text) {
    $('qa-status').textContent = text || '';
  }

  function setQaBusy(busy) {
    var send = $('qa-send');
    send.disabled = false;
    send.classList.toggle('stop', !!busy);
    send.setAttribute('aria-label', busy ? '停止生成' : '发送');
    send.innerHTML = busy ? '■' : '↑';
  }

  function toggleQaPanel() {
    var panel = $('qa-panel');
    panel.classList.toggle('hidden');
    if (!panel.classList.contains('hidden')) {
      qaRenderThread();
      $('qa-input').focus();
    }
  }

  /* ---------- 上下文圆环 ---------- */

  /** 本地估算 tokens（中文≈1字1token、英文≈4字符1token），无 usage 时兜底。 */
  function qaEstimateTokens(text) {
    var cjk = (text.match(/[\u4e00-\u9fff]/g) || []).length;
    return Math.round(cjk + (text.length - cjk) / 3.2);
  }

  function qaRenderContextRing(used) {
    var box = $('qa-context');
    if (!box) { return; }
    var pct = Math.min(100, Math.max(0, (used / QA_CONTEXT_WINDOW) * 100));
    var r = 6.5;
    var c = 2 * Math.PI * r;
    var tone = pct >= 90 ? '#d92d20' : pct >= 70 ? '#d97706' : '#2563eb';
    var offset = c * (1 - Math.max(pct, 2) / 100);
    box.innerHTML =
      '<svg viewBox="0 0 16 16" width="15" height="15" style="transform:rotate(-90deg)">' +
      '<circle cx="8" cy="8" r="' + r + '" fill="none" stroke="#e5eaf0" stroke-width="2"></circle>' +
      '<circle cx="8" cy="8" r="' + r + '" fill="none" stroke="' + tone +
      '" stroke-width="2" stroke-linecap="round" stroke-dasharray="' + c.toFixed(2) +
      '" stroke-dashoffset="' + offset.toFixed(2) + '"></circle></svg>';
    box.title = '上下文已用 ' + pct.toFixed(1) + '%（' +
      Math.round(used / 1000) + 'k / ' + Math.round(QA_CONTEXT_WINDOW / 1000) + 'k tokens）';
  }

  /** 会话累计上下文估算（无 usage 时用）：系统提示+全部问答文本。 */
  function qaEstimateThreadTokens() {
    var text = state.qa.messages.map(function (m) {
      return (m.question || '') + (m.answer || '') + (m.reasoning || '');
    }).join('');
    return qaEstimateTokens(text) + 800;
  }

  /* ---------- 渲染 ---------- */

  function qaThreadHasContent() {
    return state.qa.messages.some(function (m) { return m.question || m.answer; });
  }

  function qaRenderThread() {
    var box = $('qa-messages');
    if (!qaThreadHasContent()) {
      box.innerHTML =
        '<div class="qa-empty">' +
        '<div class="qa-empty-line">' + esc(qaModelLabel(state.qa.model)) +
        ' · 回答基于领域知识图谱</div>' +
        '<div class="qa-empty-label">试着这样问：</div>' +
        QA_SUGGESTIONS.map(function (q) {
          return '<button type="button" class="qa-suggest">' + esc(q) + '</button>';
        }).join('') +
        '</div>';
      Array.prototype.forEach.call(box.querySelectorAll('.qa-suggest'), function (button) {
        button.addEventListener('click', function () {
          $('qa-input').value = button.textContent;
          askQuestion();
        });
      });
      return;
    }
    box.innerHTML = '';
    state.qa.messages.forEach(function (turn, index) {
      box.appendChild(qaBuildTurn(turn, index));
    });
    box.scrollTop = box.scrollHeight;
  }

  function qaBuildTurn(turn, index) {
    var wrap = document.createElement('div');
    wrap.className = 'qa-turn';
    wrap.setAttribute('data-index', String(index));

    if (turn.question) {
      var row = document.createElement('div');
      row.className = 'qa-user-row';
      var bubble = document.createElement('div');
      bubble.className = 'qa-bubble user';
      bubble.textContent = turn.question;
      row.appendChild(bubble);
      wrap.appendChild(row);
    }

    if (typeof turn.answer === 'string' || turn.error) {
      var hits = document.createElement('div');
      hits.className = 'qa-hits';
      if (turn.entityCount) { hits.textContent = '已检索到 ' + turn.entityCount + ' 个相关词条'; }
      if (hits.textContent) { wrap.appendChild(hits); }

      var think = qaBuildThinking(turn);
      if (think) { wrap.appendChild(think); }

      if (turn.error) {
        var err = document.createElement('div');
        err.className = 'qa-bubble error';
        err.textContent = turn.answer || '问答失败';
        wrap.appendChild(err);
        var retry = document.createElement('button');
        retry.type = 'button';
        retry.className = 'qa-retry';
        retry.textContent = '重试';
        retry.addEventListener('click', function () {
          state.qa.messages.splice(index);
          askQuestion(turn.question);
        });
        wrap.appendChild(retry);
      } else if (turn.answer) {
        var answer = document.createElement('div');
        answer.className = 'qa-answer';
        qaRenderRichAnswer(answer, turn.answer, {
          entities: turn.entities, sources: turn.sources,
        });
        wrap.appendChild(answer);
        if (turn.interrupted) {
          var note = document.createElement('div');
          note.className = 'qa-hits';
          note.textContent = '（回答中断：' + turn.interrupted + '）';
          wrap.appendChild(note);
        }
      } else if (!turn.reasoning) {
        var waiting = document.createElement('div');
        waiting.className = 'qa-hits';
        waiting.textContent = '正在检索词条…';
        wrap.appendChild(waiting);
      }
      // 操作行每轮只有一行（复制/编辑重发/删除），且只在回答落地后出现
      // （生成中不给操作入口，避免流式期间被误删/误改）
      if (!turn.pending) { wrap.appendChild(qaBuildOps(turn, index)); }
    }
    return wrap;
  }

  /** 思考过程折叠块：生成中显示实时秒表，完成后显示"已深度思考 N 秒"。 */
  function qaBuildThinking(turn) {
    if (!turn.reasoning && turn.thinkingMs == null) { return null; }
    var details = document.createElement('details');
    details.className = 'qa-think';
    var summary = document.createElement('summary');
    var label = turn.thinkingMs != null
      ? '已深度思考 ' + (turn.thinkingMs / 1000).toFixed(1) + ' 秒'
      : '思考中 · 0.0s';
    summary.innerHTML = '<span class="qa-spark">✦</span><span class="qa-think-label">' +
      esc(label) + '</span>';
    details.appendChild(summary);
    var body = document.createElement('div');
    body.className = 'qa-think-body';
    body.textContent = turn.reasoning || '';
    details.appendChild(body);
    return details;
  }

  /** 一轮的操作行：复制 / 编辑重发 / 删除（悬停可见）。 */
  function qaBuildOps(turn, index) {
    var ops = document.createElement('div');
    ops.className = 'qa-ops';

    var copyText = turn.question && turn.answer
      ? '问：' + turn.question + '\n\n答：' + turn.answer
      : (turn.answer || turn.question || '');
    var copy = document.createElement('button');
    copy.type = 'button';
    copy.textContent = '复制';
    copy.addEventListener('click', function () {
      qaCopy(copyText, copy);
    });
    ops.appendChild(copy);

    if (turn.question) {
      var edit = document.createElement('button');
      edit.type = 'button';
      edit.textContent = '编辑重发';
      edit.addEventListener('click', function () { qaStartEdit(ops, turn, index); });
      ops.appendChild(edit);
    }

    var del = document.createElement('button');
    del.type = 'button';
    del.className = 'danger';
    del.textContent = '删除';
    del.addEventListener('click', function () { qaConfirmDelete(ops, index); });
    ops.appendChild(del);
    return ops;
  }

  /** 复制：优先异步剪贴板，失败回落 textarea+execCommand（合成手势下仍可用）。 */
  function qaCopy(text, button) {
    function fallback() {
      try {
        var ta = document.createElement('textarea');
        ta.value = text;
        ta.setAttribute('readonly', '');
        ta.style.cssText = 'position:fixed;top:-1000px;opacity:0';
        document.body.appendChild(ta);
        ta.select();
        var ok = document.execCommand('copy');
        ta.remove();
        return ok;
      } catch (e) { return false; }
    }
    function done(ok) {
      if (!ok) { button.textContent = '复制失败'; }
      else { button.textContent = '已复制'; }
      setTimeout(function () { button.textContent = '复制'; }, 1500);
    }
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(function () { done(true); },
        function () { done(fallback()); });
    } else {
      done(fallback());
    }
  }

  /** 编辑重发：丢弃该轮及其后的对话，用新问题重跑（与主流问答一致）。 */
  function qaStartEdit(ops, turn, index) {
    var wrap = ops.parentNode;
    var row = wrap.querySelector('.qa-user-row');
    if (!row) { return; }
    var box = document.createElement('div');
    box.className = 'qa-edit-box';
    box.innerHTML = '<textarea rows="3"></textarea>' +
      '<div class="qa-edit-hint"><span>Enter 发送 · Esc 取消</span>' +
      '<button type="button" class="qa-cancel">取消</button>' +
      '<button type="button" class="qa-submit primary">发送</button></div>';
    var area = box.querySelector('textarea');
    area.value = turn.question;
    row.replaceWith(box);
    ops.classList.add('pinned');
    area.focus();
    area.setSelectionRange(area.value.length, area.value.length);

    function submit() {
      var text = area.value.trim();
      if (!text) { return; }
      state.qa.messages.splice(index);
      askQuestion(text);
    }
    box.querySelector('.qa-submit').addEventListener('click', submit);
    box.querySelector('.qa-cancel').addEventListener('click', function () {
      qaRenderThread();
    });
    area.addEventListener('keydown', function (evt) {
      if (evt.key === 'Enter' && !evt.shiftKey) { evt.preventDefault(); submit(); }
      else if (evt.key === 'Escape') { qaRenderThread(); }
    });
  }

  /** 删除：两步确认（先变成"确认删除/取消"，4秒后自动收回）。 */
  function qaConfirmDelete(ops, index) {
    if (ops.getAttribute('data-confirm') === '1') { return; }
    ops.setAttribute('data-confirm', '1');
    ops.classList.add('pinned');
    ops.innerHTML = '<button type="button" class="danger qa-del-yes">确认删除</button>' +
      '<button type="button" class="qa-del-no">取消</button>';
    var timer = setTimeout(restore, 4000);
    function restore() {
      clearTimeout(timer);
      state.qa.messages.splice(index, 1);
      ops.removeAttribute('data-confirm');
      qaRenderThread();
    }
    ops.querySelector('.qa-del-yes').addEventListener('click', function () {
      state.qa.messages.splice(index, 1);
      qaRenderThread();
    });
    ops.querySelector('.qa-del-no').addEventListener('click', function () {
      clearTimeout(timer);
      ops.removeAttribute('data-confirm');
      qaRenderThread();
    });
  }

  /** 新建会话：已有对话时两步确认（4秒自动收回），空对话时直接复位。 */
  function qaStartNewSession(button) {
    function reset() {
      button.removeAttribute('data-confirm');
      button.classList.remove('confirming');
      button.innerHTML = '<span class="qa-new-icon">✎</span>新建会话';
      if (state.qa.controller) { state.qa.controller.abort(); }
      state.qa.messages = [];
      state.qa.usedTokens = 0;
      qaRenderThread();
      qaRenderContextRing(0);
      setQaStatus('');
      $('qa-input').focus();
    }
    if (!qaThreadHasContent()) { reset(); return; }
    if (button.getAttribute('data-confirm') === '1') { reset(); return; }
    button.setAttribute('data-confirm', '1');
    button.classList.add('confirming');
    button.textContent = '确认清空？';
    setTimeout(function () {
      if (button.getAttribute('data-confirm') === '1') {
        button.removeAttribute('data-confirm');
        button.classList.remove('confirming');
        button.innerHTML = '<span class="qa-new-icon">✎</span>新建会话';
      }
    }, 4000);
  }

  /** 答案富文本：【实体】→可点击chip，[n]→来源链接。
      同时做一层 Markdown 兜底清理（T-096）：提示词已要求纯文本，但模型偶尔仍
      输出 **加粗** / # 标题 / 反引号，前端不渲染 Markdown，会把符号原样显示出来。 */
  function qaRenderRichAnswer(target, text, meta) {
    var html = esc(text)
      .replace(/\*\*([^*]+)\*\*/g, '$1')
      .replace(/^#{1,6}\s+/gm, '')
      .replace(/^\s*[-*]\s+/gm, '· ')
      .replace(/`([^`]+)`/g, '$1');
    if (meta) {
      Object.keys(meta.entities || {}).forEach(function (name) {
        var id = meta.entities[name];
        html = html.split('【' + esc(name) + '】').join(
          '<span class="qa-chip" data-entity="' + id + '">' + esc(name) + '</span>');
      });
      Object.keys(meta.sources || {}).forEach(function (idx) {
        var source = meta.sources[idx];
        var label = '[' + idx + ']';
        if (source && source.url) {
          html = html.split(label).join(
            '<a href="' + esc(source.url) + '" target="_blank" rel="noopener" ' +
            'title="' + esc(source.title || '') + '">' + label + '</a>');
        }
      });
    }
    target.innerHTML = html;
  }

  /* ---------- 提问（SSE） ---------- */

  function askQuestion(prefill) {
    var input = $('qa-input');
    var question = (prefill != null ? prefill : input.value).trim();
    if (!question || state.qa.controller) { return; }
    input.value = '';

    var turn = {
      question: question, answer: '', reasoning: '', thinkingMs: null,
      entities: null, sources: null, entityCount: 0, error: null, interrupted: null,
      pending: true,
    };
    state.qa.messages.push(turn);
    qaRenderThread();
    var box = $('qa-messages');
    var wrap = box.lastElementChild;
    var answerNode = null;
    var thinkSummary = null;
    var thinkBody = null;
    var startedAt = performance.now();
    var timer = setInterval(function () {
      if (thinkSummary && turn.thinkingMs == null) {
        thinkSummary.querySelector('.qa-think-label').textContent =
          '思考中 · ' + ((performance.now() - startedAt) / 1000).toFixed(1) + 's';
      }
    }, 200);

    /** 懒建"思考"块与正文节点（首帧不预建空壳，避免出现空行）。 */
    function ensureThink() {
      if (thinkSummary) { return; }
      var block = qaBuildThinking({ reasoning: turn.reasoning, thinkingMs: null });
      if (!block) { return; }
      if (answerNode) { wrap.insertBefore(block, answerNode); } else { wrap.appendChild(block); }
      thinkSummary = block.querySelector('summary');
      thinkBody = block.querySelector('.qa-think-body');
      block.open = true;
    }

    function ensureAnswer() {
      if (answerNode) { return; }
      var waiting = wrap.querySelector('.qa-hits');
      answerNode = document.createElement('div');
      answerNode.className = 'qa-answer';
      if (waiting && waiting.textContent === '正在检索词条…') { waiting.remove(); }
      wrap.appendChild(answerNode);
    }

    function finalize(errorMessage) {
      clearInterval(timer);
      if (!turn.answer) {
        if (errorMessage) {
          turn.error = true;
          turn.answer = errorMessage;
        } else {
          turn.error = true;
          turn.answer = '（模型没有返回内容，请重试）';
        }
      } else if (errorMessage) {
        turn.interrupted = errorMessage;
      }
      if (turn.thinkingMs == null) {
        turn.thinkingMs = Math.round(performance.now() - startedAt);
      }
      turn.pending = false;
      setQaStatus('');
      setQaBusy(false);
      state.qa.controller = null;
      qaRenderThread();
    }

    function handleSseBlock(block) {
      var event = 'message';
      var dataText = '';
      block.split('\n').forEach(function (line) {
        if (line.indexOf('event:') === 0) { event = line.slice(6).trim(); }
        else if (line.indexOf('data:') === 0) { dataText = line.slice(5).trim(); }
      });
      if (!dataText) { return; }
      var data;
      try { data = JSON.parse(dataText); } catch (e) { return; }
      if (event === 'status') {
        if (data.model) {
          state.qa.model = data.model;
          state.qa.effort = data.reasoning_effort;
          $('qa-model').textContent = qaModelLabel(data.model);
        }
        setQaStatus(QA_STAGES[data.stage] || data.stage || '处理中…');
      } else if (event === 'reasoning') {
        turn.reasoning += data.text || '';
        ensureThink();
        if (thinkBody) { thinkBody.textContent = turn.reasoning; }
        box.scrollTop = box.scrollHeight;
      } else if (event === 'token') {
        if (turn.thinkingMs == null && turn.reasoning) {
          turn.thinkingMs = Math.round(performance.now() - startedAt);
        }
        turn.answer += data.text || '';
        ensureAnswer();
        answerNode.textContent = turn.answer;
        box.scrollTop = box.scrollHeight;
      } else if (event === 'meta') {
        turn.entities = data.entities;
        turn.sources = data.sources;
        turn.entityCount = Object.keys(data.entities || {}).length;
      } else if (event === 'done') {
        if (data.usage && data.usage.prompt_tokens) {
          state.qa.usedTokens = data.usage.prompt_tokens;
          qaRenderContextRing(state.qa.usedTokens);
        }
        finalize(null);
      } else if (event === 'error') {
        finalize(data.message || '问答失败');
      }
    }

    var controller = new AbortController();
    state.qa.controller = controller;
    setQaBusy(true);
    setQaStatus('正在连接…');
    fetch('/api/qa', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question: question }),
      signal: controller.signal,
    }).then(function (response) {
      if (!response.ok || !response.body) {
        return response.json().catch(function () { return {}; }).then(function (payload) {
          throw new Error((payload && payload.error) || ('HTTP ' + response.status));
        });
      }
      var reader = response.body.getReader();
      var decoder = new TextDecoder('utf-8');
      var buffer = '';
      function pump() {
        return reader.read().then(function (result) {
          if (result.done) { return; }
          buffer += decoder.decode(result.value, { stream: true });
          var blocks = buffer.split('\n\n');
          buffer = blocks.pop();
          blocks.forEach(handleSseBlock);
          return pump();
        });
      }
      return pump();
    }).then(function () {
      finalize('连接已关闭');
    }).catch(function (error) {
      if (error && error.name === 'AbortError') {
        setQaStatus('已停止');
        setQaBusy(false);
        state.qa.controller = null;
        if (!turn.answer) {
          turn.answer = '已停止';
          turn.error = true;
        }
        if (turn.thinkingMs == null) {
          turn.thinkingMs = Math.round(performance.now() - startedAt);
        }
        turn.pending = false;
        qaRenderThread();
      } else {
        // 网络层错误（服务没起来/端口不通）浏览器只给英文 "Failed to fetch"，
        // 中文化后用户才知道该去启动服务（T-101）。
        finalize(humanError(error));
      }
    });
  }

  /* ---------- 初始化 ---------- */

  /* ---------- 缩放条 ---------- */

  function graphZoom() {
    var graph = state.graph;
    if (!graph) { return 1; }
    try { return graph.getZoom(); } catch (e) { return 1; }
  }

  /* 离视口中心最近的节点（滑块/±缩放锚定用，避免缩进布局空洞） */
  function nearestNodeToCenter(centerWorld) {
    if (!centerWorld || !state.graphData) { return null; }
    var best = null;
    var bestDist = Infinity;
    state.graphData.nodes.forEach(function (n) {
      if (n.x == null || n.y == null) { return; }
      var dx = n.x - centerWorld[0];
      var dy = n.y - centerWorld[1];
      var d = dx * dx + dy * dy;
      if (d < bestDist) {
        bestDist = d;
        best = n;
      }
    });
    return best ? [best.x, best.y] : null;
  }

  function applyZoomTo(zoom) {
    var graph = state.graph;
    if (!graph) { return; }
    if (graph.lite) {
      var center = graph.getCenter();
      var anchor = nearestNodeToCenter([center.x, center.y]);
      if (anchor) { graph.zoomTo(zoom, anchor[0], anchor[1]); }
      else { graph.zoomTo(zoom); }
      return;
    }
    zoom = Math.min(8, Math.max(0.05, zoom));
    try {
      // G6 v5.1.1 经验公式（实测 zoom∈{0.5,1.5,2,3,4} 均精确命中）：
      // zoomTo后视口中心变为C，再 translateBy([(C-A)*zoom]) 可将中心精确移到锚点A。
      // getCanvasByClient/getClientByCanvas在部分缩放档位不可靠，故锚点与平移都用getViewportCenter。
      var c0 = graph.getViewportCenter();
      var anchor = nearestNodeToCenter(c0);
      graph.zoomTo(zoom, false);
      if (anchor) {
        var c1 = graph.getViewportCenter();
        graph.translateBy(
          [(c1[0] - anchor[0]) * zoom, (c1[1] - anchor[1]) * zoom], false);
      }
    } catch (e) {
      try { graph.zoomTo(zoom, false); } catch (e2) { /* 忽略 */ }
    }
  }

  /** 缩放条更新：合并到下一帧、且值没变就不写DOM（滚轮/拖拽高频触发时
      每事件写一次 slider.value+textContent 会带来额外的样式/布局工作，T-084）。 */
  var zoomBarRaf = 0;
  function scheduleZoomBar() {
    if (zoomBarRaf) { return; }
    zoomBarRaf = requestAnimationFrame(function () {
      zoomBarRaf = 0;
      updateZoomBar();
    });
  }

  function updateZoomBar() {
    if (document.activeElement === $('zoom-slider')) { return; }
    var zoom = graphZoom();
    var value = String(Math.max(-90, Math.min(60, Math.round(Math.log2(zoom) * 20))));
    var slider = $('zoom-slider');
    if (slider.value !== value) { slider.value = value; }
    var text = Math.round(zoom * 100) + '%';
    var pct = $('zoom-pct');
    if (pct.textContent !== text) { pct.textContent = text; }
  }

  /* ---------- 节点标签浮层（G6小图自绘；lite引擎内部绘制） ----------
     T-099 起 G6 只用于邻居视图（选中实体+一跳邻居，几十个节点），
     核心子图与全量图都在 lite 引擎里画标签，本浮层与下面的限幅逻辑对它不生效。 */

  var LABEL_MIN_SCREEN_RADIUS = 3; // 节点屏幕半径低于该值不画标签（避免总览糊成一团）
  var LABEL_MAX_CHARS = 14;        // 标签截断长度（与lite一致）
  var LABEL_CELL = 6;              // 碰撞检测网格单元（屏幕px）
  var G6_MAX_SCREEN_R = 12;        // 邻居视图节点屏幕半径上限（G6小图；lite自带MAX_SCREEN_R）
  var g6SizeTimer = 0;
  var labelOrderCache = { data: null, ordered: null };   // 标签绘制顺序缓存（T-084）

  function clampG6NodeSizes() {
    // G6节点屏幕半径有界（D-147）：放大时把世界size反向调小，屏幕直径不再无限增长
    var graph = state.graph;
    if (!graph || graph.lite) { return; }
    clearTimeout(g6SizeTimer);
    g6SizeTimer = setTimeout(function () {
      var zoom;
      try { zoom = graph.getZoom(); } catch (e) { return; }
      if (!isFinite(zoom) || zoom <= 0) { return; }
      var changed = false;
      var pending = [];
      state.graphData.nodes.forEach(function (n) {
        var key = nodeKey(n.id);
        var current;
        try { current = graph.getNodeData(key); } catch (e) { return; }
        if (!current || !current.style) { return; }
        var worldSize = n.size || 8;
        var screenR = worldSize * zoom;
        var target = screenR > G6_MAX_SCREEN_R ? G6_MAX_SCREEN_R / zoom : worldSize;
        target = Math.round(target * 10) / 10;
        if (Math.abs((current.style.size || worldSize) - target) > 0.05) {
          try {
            // G6 v5: updateNodeData接受[{id, style}]数组；style整体传回
            // （保留x/y布局坐标），避免部分更新丢失位置
            pending.push(graph.updateNodeData([{
              id: key,
              style: Object.assign({}, current.style, { size: target }),
            }]));
            changed = true;
          } catch (e) { /* 忽略 */ }
        }
      });
      // 必须显式重绘，而且要**等更新落库之后**再重绘：updateNodeData 是异步的
      // （返回 Promise），同步调用 draw() 可能画在更新生效之前——那就会留下
      // "未限幅的大圆"，直到用户缩放/拖拽才恢复（T-093/T-095 邻居视图实测）。
      if (changed) {
        Promise.all(pending).then(function () {
          try { graph.draw(); } catch (e) { /* 忽略 */ }
        }, function () { /* 忽略 */ });
      }
      redrawLabels();
    }, 60);
  }

  function redrawLabels() {
    var overlay = $('label-overlay');
    var graph = state.graph;
    var container = $('graph');
    var dpr = window.devicePixelRatio || 1;
    var w = container.clientWidth;
    var h = container.clientHeight;
    overlay.width = Math.round(w * dpr);
    overlay.height = Math.round(h * dpr);
    var ctx = overlay.getContext('2d');
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, overlay.width, overlay.height);
    if (!graph || graph.lite || !state.labels || !state.graphData) { return; }
    var zoom;
    try { zoom = graph.getZoom(); } catch (e) { return; }
    var posById = {};
    try {
      graph.getNodeData().forEach(function (node) {
        if (node.style && typeof node.style.x === 'number') {
          posById[String(node.id)] = [node.style.x, node.style.y];
        }
      });
    } catch (e) { /* 忽略 */ }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.font = '12px "Segoe UI","Microsoft YaHei",sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'bottom';
    var camX = 0;
    var camY = 0;
    try {
      // getViewportCenter返回视口中心的世界坐标（getCanvasByClient在部分缩放档位不可靠）
      var centerWorld = graph.getViewportCenter();
      camX = centerWorld[0];
      camY = centerWorld[1];
      if (!isFinite(camX) || !isFinite(camY)) {
        var viaClient = graph.getCanvasByClient([w / 2, h / 2]);
        camX = viaClient[0];
        camY = viaClient[1];
      }
    } catch (e) { /* 忽略 */ }
    // 碰撞网格：选中实体标签最高优先（先画先占），重要节点次之，普通节点让位
    var gw = Math.max(1, Math.ceil(w / LABEL_CELL));
    var gh = Math.max(1, Math.ceil(h / LABEL_CELL));
    var gridArr = new Uint8Array(gw * gh);
    var selectedId = state.currentDetail ? state.currentDetail.id : null;
    function truncateName(name) {
      if (name.length <= LABEL_MAX_CHARS) { return name; }
      return name.slice(0, LABEL_MAX_CHARS - 1) + '…';
    }
    /** 圆角矩形路径（标签底片用；canvas 无内置 roundRect）。 */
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

    function drawLabel(node, pos, screenR, text, emphasis) {
      // 与全量图同一套"地图式标签"（T-083）：白底片 + 整块碰撞 + 夹取进视口，
      // 靠边不会被切成半截字，密集区也不会互相压字。
      var px = (pos[0] - camX) * zoom + w / 2;
      var py = (pos[1] - camY) * zoom + h / 2;
      if (px < -240 || py < -60 || px > w + 240 || py > h + 60) { return; }
      ctx.font = emphasis
        ? '600 12px "Segoe UI","Microsoft YaHei",sans-serif'
        : '12px "Segoe UI","Microsoft YaHei",sans-serif';
      var textW = ctx.measureText(text).width;
      var boxW = textW + 10;
      var boxH = 16;
      var cxBox = Math.max(boxW / 2 + 3, Math.min(w - boxW / 2 - 3, px));
      var cyBox = py - screenR - 4 - boxH / 2;
      cyBox = Math.max(boxH / 2 + 3, Math.min(h - boxH / 2 - 3, cyBox));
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
      if (overlap) { return; }
      for (var gx2 = gx0; gx2 <= gx1; gx2++) {
        for (var gy2 = gy0; gy2 <= gy1; gy2++) { gridArr[gy2 * gw + gx2] = 1; }
      }
      roundRect(ctx, cxBox - boxW / 2, cyBox - boxH / 2, boxW, boxH, 4);
      ctx.fillStyle = 'rgba(255,255,255,0.86)';
      ctx.fill();
      ctx.fillStyle = emphasis ? '#172033' : '#334155';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(text, cxBox, cyBox + 0.5);
    }
    // 选中态：只画该实体与邻居节点的标签（D-155）
    if (selectedId !== null) {
      var focusIds = [selectedId];
      if (state.currentDetail && state.currentDetail.neighbors) {
        state.currentDetail.neighbors.forEach(function (nb) {
          if (focusIds.indexOf(nb.id) < 0) { focusIds.push(nb.id); }
        });
      }
      focusIds.forEach(function (fid) {
        var fn = state.graphData.nodes.filter(function (n) {
          return n.id === fid;
        })[0];
        if (!fn) { return; }
        var fPos = posById[nodeKey(fn.id)] ||
          (fn.x != null ? [fn.x, fn.y] : null);
        if (fPos) {
          drawLabel(fn, fPos, Math.min((fn.size || 8) * zoom, 18), truncateName(fn.name));
        }
      });
      return;
    }
    var ordered;
    // 按degree降序的绘制顺序按数据集缓存：视口每次变化都要重画标签，
    // 每次都排序整张图是纯浪费（T-084）
    if (labelOrderCache.data === state.graphData && labelOrderCache.ordered) {
      ordered = labelOrderCache.ordered;
    } else {
      ordered = state.graphData.nodes.slice().sort(function (a, b) {
        if (b.degree !== a.degree) { return b.degree - a.degree; }
        if (b.mention_count !== a.mention_count) { return b.mention_count - a.mention_count; }
        return a.id - b.id;
      });
      labelOrderCache.data = state.graphData;
      labelOrderCache.ordered = ordered;
    }
    ordered.forEach(function (n) {
      if (n.id === selectedId) { return; }
      var pos = posById[nodeKey(n.id)] ||
        (n.x != null ? [n.x, n.y] : null);
      if (!pos) { return; }
      var screenR = (n.size || 8) * zoom;
      if (screenR < LABEL_MIN_SCREEN_RADIUS) { return; }
      drawLabel(n, pos, screenR, truncateName(n.name));
    });
  }

  function bindUI() {
    // 视图单选组：全量（默认）/ 核心子图 / 邻居视图（选中实体后可用）
    $('mode-all').addEventListener('change', function () {
      if ($('mode-all').checked) { setViewMode('all'); }
    });
    $('mode-core').addEventListener('change', function () {
      if ($('mode-core').checked) { setViewMode('core'); }
    });
    $('mode-neighbors').addEventListener('change', function () {
      if ($('mode-neighbors').checked) { setViewMode('neighbors'); }
    });
    // 容器尺寸变化（抽屉开合/窗口缩放）：重算画布尺寸，避免canvas盖住相邻面板
    if (typeof ResizeObserver !== 'undefined') {
      var resizeObserver = new ResizeObserver(function () {
        clearTimeout(state.resizeTimer);
        state.resizeTimer = setTimeout(function () {
          var graph = state.graph;
          if (!graph) { return; }
          try {
            var box = $('graph');
            var w = box.clientWidth;
            var h = box.clientHeight;
            var last = state.lastGraphSize;
            if (graph.lite) {
              graph.resize();
              // 画布尺寸明显变化（改窗口/跨分辨率断点）时重新适应视图：T-089 的
              // "按轴拉伸"是按当前画布算的，不重算的话内容会溢出或留大片空白
              // （实测把视口从 2560 缩到 1280，内容宽度会是画布的 2 倍）。
              // 小于 80px 的细微变化只重绘，保留用户当前缩放位置。
              if (!last || Math.abs(w - last[0]) > 80 || Math.abs(h - last[1]) > 80) {
                graph.fit();
                state.lastGraphSize = [w, h];
              }
            } else {
              graph.resize();
              graph.fitView();
              state.lastGraphSize = [w, h];
            }
            updateZoomBar();
            redrawLabels();
          } catch (e) { /* 渲染初期忽略 */ }
        }, 100);
      });
      resizeObserver.observe($('graph'));
    }
    // 非线性滚轮缩放（仅G6小图；lite自绘引擎内部已处理滚轮）
    $('graph').addEventListener('wheel', function (evt) {
      var graph = state.graph;
      if (!graph || graph.lite) { return; }
      evt.preventDefault();
      var zoom;
      try { zoom = graph.getZoom(); } catch (e) { return; }
      var k = 0.0012 * (0.6 + 0.5 * Math.log1p(zoom));
      var factor = Math.exp(-evt.deltaY * k);
      var next = Math.min(8, Math.max(0.05, zoom * factor));
      try {
        // 滚轮锚定（D-155）：G6的zoomTo(origin)语义不可靠会导致缩放中心
        // 偏移（核心子图用户反馈）。用D-143经验公式：先算鼠标世界点
        // （getViewportCenter可靠+屏幕偏移换算），zoomTo后再translateBy
        // 使鼠标下的世界点在缩放前后保持不动。
        var rect = $('graph').getBoundingClientRect();
        var mx = evt.clientX - rect.left;
        var my = evt.clientY - rect.top;
        var c0 = graph.getViewportCenter();
        var wx = c0[0] + (mx - rect.width / 2) / zoom;
        var wy = c0[1] + (my - rect.height / 2) / zoom;
        var ax = wx - (mx - rect.width / 2) / next;
        var ay = wy - (my - rect.height / 2) / next;
        graph.zoomTo(next, false);
        var c1 = graph.getViewportCenter();
        graph.translateBy(
          [(c1[0] - ax) * next, (c1[1] - ay) * next], false);
      } catch (e) {
        graph.zoomTo(next, false);
      }
    }, { passive: false });
    // 水平缩放条
    $('zoom-slider').addEventListener('input', function () {
      var value = Number($('zoom-slider').value);
      // 拖动条是连续交互：声明交互期，走降载帧（停手后自动补全质量帧）
      if (state.graph && state.graph.startInteracting) { state.graph.startInteracting(); }
      applyZoomTo(Math.pow(2, value / 20));
    });
    $('zoom-in').addEventListener('click', function () {
      applyZoomTo(graphZoom() * 1.25);
    });
    $('zoom-out').addEventListener('click', function () {
      applyZoomTo(graphZoom() / 1.25);
    });
    $('zoom-fit').addEventListener('click', function () {
      var graph = state.graph;
      if (!graph) { return; }
      try {
        if (graph.lite) { graph.fit(); } else { graph.fitView(); }
      } catch (e) { /* 忽略 */ }
      updateZoomBar();
    });
    $('search-input').addEventListener('input', function () {
      clearTimeout(state.searchTimer);
      var query = $('search-input').value;
      state.searchTimer = setTimeout(function () { doSearch(query); }, 200);
    });
    // 再次点击/聚焦搜索框时：已有内容则重新弹出下拉结果
    $('search-input').addEventListener('focus', function () {
      var query = $('search-input').value;
      if (query.trim()) { doSearch(query); }
    });
    document.addEventListener('click', function (evt) {
      if (!evt.target.closest('.search-box')) { hideSearchResults(); }
    });
    bindFilters();
    // 图谱问答：仅在线模式可用（静态导出无LLM，隐藏入口）
    if (!STATIC_MODE) {
      $('qa-fab').classList.remove('hidden');
      $('qa-fab').addEventListener('click', toggleQaPanel);
      $('qa-close').addEventListener('click', function () {
        $('qa-panel').classList.add('hidden');
      });
      // 新建会话（有对话时两步确认）
      $('qa-new').addEventListener('click', function () {
        qaStartNewSession($('qa-new'));
      });
      // 发送键：生成中即"停止"（同一个圆形按钮，与主流问答一致）
      $('qa-send').addEventListener('click', function () {
        if (state.qa.controller) { state.qa.controller.abort(); return; }
        askQuestion();
      });
      $('qa-input').addEventListener('keydown', function (evt) {
        if (evt.key === 'Enter' && !evt.shiftKey) {
          evt.preventDefault();
          askQuestion();
        }
      });
      // 输入时同步上下文估算（尚无 usage 时圆环也有读数）
      $('qa-input').addEventListener('input', function () {
        if (!state.qa.messages.length) { return; }
        qaRenderContextRing(state.qa.usedTokens || qaEstimateThreadTokens());
      });
      $('qa-messages').addEventListener('click', function (evt) {
        var chip = evt.target.closest('.qa-chip');
        if (chip) {
          var id = Number(chip.getAttribute('data-entity'));
          if (id) { openDrawer(id); }
        }
      });
      $('qa-model').textContent = qaModelLabel(state.qa.model);
      setQaBusy(false);   // 初始化圆形发送键的图标（↑）
      qaRenderThread();
      qaRenderContextRing(0);
    }
  }

  document.addEventListener('DOMContentLoaded', function () {
    bindUI();
    window.__mmkgState = state; // E2E/调试钩子：暴露内部状态供自动化检查
    loadStats().then(function () {
      renderLegend();
      return setViewMode('all');
    }).catch(function (error) {
      setStatus('加载失败：' + error.message +
        '（请确认已运行 python kg_visualization/run.py serve）');
    });
  });
})();

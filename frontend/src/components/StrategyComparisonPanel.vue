<template>
  <div class="comparison-panel">
    <div class="panel-header">
      <span class="panel-title">📊 策略回放对比器</span>
      <span v-if="running" class="running-badge">
        <span class="pulse"></span> 回放中
      </span>
    </div>

    <div class="config-section">
      <div class="config-row">
        <label class="config-label">基线策略</label>
        <select v-model="selectedBaseline" class="config-select">
          <option v-for="b in baselines" :key="b.id" :value="b.id">
            {{ b.name }} - {{ b.description }}
          </option>
        </select>
      </div>
      <div class="config-row">
        <label class="config-label">仿真步数</label>
        <input v-model.number="maxSteps" type="number" min="12" max="500" class="config-input" />
      </div>
      <div class="config-row">
        <label class="config-label">随机种子</label>
        <input v-model.number="seed" type="number" min="0" class="config-input" />
      </div>
      <button class="btn-run" @click="runComparison" :disabled="running">
        {{ running ? '运行中...' : '开始对比' }}
      </button>
    </div>

    <div v-if="comparisonResult" class="comparison-summary">
      <div class="summary-grid">
        <div class="summary-item marl">
          <span class="summary-label">MARL 策略</span>
          <span class="summary-value">{{ marlFinalReward.toFixed(1) }}</span>
        </div>
        <div class="summary-item baseline">
          <span class="summary-label">{{ currentBaselineName }}</span>
          <span class="summary-value">{{ baselineFinalReward.toFixed(1) }}</span>
        </div>
        <div class="summary-item diff" :class="{ positive: improvement > 0, negative: improvement < 0 }">
          <span class="summary-label">相对提升</span>
          <span class="summary-value">
            {{ improvement > 0 ? '+' : '' }}{{ improvement.toFixed(1) }}
            ({{ improvementPct > 0 ? '+' : '' }}{{ improvementPct.toFixed(1) }}%)
          </span>
        </div>
      </div>
    </div>

    <div class="chart-container">
      <div class="chart-tabs">
        <button
          v-for="tab in chartTabs"
          :key="tab.id"
          class="chart-tab"
          :class="{ active: activeChart === tab.id }"
          @click="activeChart = tab.id"
        >
          {{ tab.name }}
        </button>
      </div>
      <div ref="chartRef" class="chart-area"></div>
    </div>

    <div v-if="comparisonResult && playbackMode" class="playback-controls">
      <div class="playback-info">
        <span>回放步数: {{ currentPlaybackStep }} / {{ totalPlaybackSteps }}</span>
        <span>MARL: {{ playbackMarlReward.toFixed(1) }}</span>
        <span>{{ currentBaselineName }}: {{ playbackBaselineReward.toFixed(1) }}</span>
      </div>
      <div class="playback-buttons">
        <button @click="resetPlayback" :disabled="playing" class="playback-btn">⏮</button>
        <button @click="prevStep" :disabled="playing || currentPlaybackStep <= 0" class="playback-btn">◀</button>
        <button @click="togglePlayback" class="playback-btn play-btn">
          {{ playing ? '⏸' : '▶' }}
        </button>
        <button @click="nextStep" :disabled="playing || currentPlaybackStep >= totalPlaybackSteps - 1" class="playback-btn">▶</button>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, computed, onMounted, onUnmounted, watch, nextTick } from 'vue'
import * as echarts from 'echarts'
import { comparisonAPI } from '../api'

const emit = defineEmits(['playbackUpdate'])

const selectedBaseline = ref('equal_increment')
const maxSteps = ref(48)
const seed = ref(42)
const baselines = ref([])
const comparisonResult = ref(null)
const running = ref(false)
const chartRef = ref(null)
let chartInstance = null

const playbackMode = ref(true)
const activeChart = ref('cumulative')
const currentPlaybackStep = ref(0)
const playing = ref(false)
let playbackInterval = null

const chartTabs = [
  { id: 'cumulative', name: '累计奖励对比' },
  { id: 'step', name: '单步奖励对比' },
  { id: 'actions', name: '动作对比' }
]

const totalPlaybackSteps = computed(() => {
  if (!comparisonResult.value) return 0
  return comparisonResult.value.marl?.steps?.length || 0
})

const marlFinalReward = computed(() => {
  return comparisonResult.value?.marl?.final_cumulative_reward || 0
})

const baselineFinalReward = computed(() => {
  return comparisonResult.value?.baseline?.final_cumulative_reward || 0
})

const improvement = computed(() => {
  return marlFinalReward.value - baselineFinalReward.value
})

const improvementPct = computed(() => {
  if (baselineFinalReward.value === 0) return 0
  return (improvement.value / Math.abs(baselineFinalReward.value)) * 100
})

const currentBaselineName = computed(() => {
  const b = baselines.value.find(x => x.id === selectedBaseline.value)
  return b?.name || '基线策略'
})

const playbackMarlReward = computed(() => {
  if (!comparisonResult.value) return 0
  const steps = comparisonResult.value.cumulative_rewards?.marl || []
  return steps[currentPlaybackStep.value] || 0
})

const playbackBaselineReward = computed(() => {
  if (!comparisonResult.value) return 0
  const steps = comparisonResult.value.cumulative_rewards?.baseline || []
  return steps[currentPlaybackStep.value] || 0
})

async function loadBaselines() {
  try {
    const res = await comparisonAPI.baselines()
    baselines.value = res.data
  } catch (e) {
    console.error('Load baselines failed:', e)
  }
}

async function runComparison() {
  running.value = true
  try {
    const res = await comparisonAPI.run(maxSteps.value, selectedBaseline.value, seed.value, false)
    comparisonResult.value = res.data
    currentPlaybackStep.value = 0
    await nextTick()
    renderChart()
  } catch (e) {
    console.error('Comparison failed:', e)
  } finally {
    running.value = false
  }
}

function renderChart() {
  if (!chartRef.value || !comparisonResult.value) return
  if (!chartInstance) {
    chartInstance = echarts.init(chartRef.value, 'dark')
  }

  const steps = Array.from({ length: totalPlaybackSteps.value }, (_, i) => i)
  const marlData = comparisonResult.value.cumulative_rewards?.marl || []
  const baselineData = comparisonResult.value.cumulative_rewards?.baseline || []
  const marlStepRewards = comparisonResult.value.step_rewards?.marl || []
  const baselineStepRewards = comparisonResult.value.step_rewards?.baseline || []

  const option = activeChart.value === 'cumulative' ? {
    tooltip: { trigger: 'axis' },
    legend: { data: ['MARL 策略', currentBaselineName.value], top: 0 },
    grid: { left: 50, right: 20, top: 30, bottom: 30 },
    xAxis: { type: 'category', data: steps, name: 'Step', axisLabel: { color: '#90a4ae' } },
    yAxis: { type: 'value', name: '累计奖励', axisLabel: { color: '#90a4ae' } },
    series: [
      {
        name: 'MARL 策略',
        type: 'line',
        data: marlData,
        smooth: true,
        lineStyle: { color: '#4fc3f7', width: 2 },
        itemStyle: { color: '#4fc3f7' },
        areaStyle: { color: 'rgba(79, 195, 247, 0.1)' }
      },
      {
        name: currentBaselineName.value,
        type: 'line',
        data: baselineData,
        smooth: true,
        lineStyle: { color: '#ffa726', width: 2, type: 'dashed' },
        itemStyle: { color: '#ffa726' },
        areaStyle: { color: 'rgba(255, 167, 38, 0.1)' }
      }
    ]
  } : activeChart.value === 'step' ? {
    tooltip: { trigger: 'axis' },
    legend: { data: ['MARL 策略', currentBaselineName.value], top: 0 },
    grid: { left: 50, right: 20, top: 30, bottom: 30 },
    xAxis: { type: 'category', data: steps, name: 'Step', axisLabel: { color: '#90a4ae' } },
    yAxis: { type: 'value', name: '单步奖励', axisLabel: { color: '#90a4ae' } },
    series: [
      {
        name: 'MARL 策略',
        type: 'bar',
        data: marlStepRewards,
        itemStyle: { color: 'rgba(79, 195, 247, 0.8)' }
      },
      {
        name: currentBaselineName.value,
        type: 'bar',
        data: baselineStepRewards,
        itemStyle: { color: 'rgba(255, 167, 38, 0.8)' }
      }
    ]
  } : {
    tooltip: { trigger: 'axis' },
    legend: { data: ['PV', 'BESS', 'Diesel', 'Flex Load'], top: 0 },
    grid: { left: 50, right: 20, top: 30, bottom: 30 },
    xAxis: { type: 'category', data: steps, name: 'Step', axisLabel: { color: '#90a4ae' } },
    yAxis: { type: 'value', name: '动作值', min: -1, max: 1, axisLabel: { color: '#90a4ae' } },
    series: [
      {
        name: 'PV',
        type: 'line',
        data: comparisonResult.value.marl?.steps?.map(s => s.actions?.pv?.[0] || 0) || [],
        smooth: true,
        lineStyle: { color: '#66bb6a', width: 1.5 },
        itemStyle: { color: '#66bb6a' }
      },
      {
        name: 'BESS',
        type: 'line',
        data: comparisonResult.value.marl?.steps?.map(s => s.actions?.bess?.[0] || 0) || [],
        smooth: true,
        lineStyle: { color: '#4fc3f7', width: 1.5 },
        itemStyle: { color: '#4fc3f7' }
      },
      {
        name: 'Diesel',
        type: 'line',
        data: comparisonResult.value.marl?.steps?.map(s => s.actions?.diesel?.[0] || 0) || [],
        smooth: true,
        lineStyle: { color: '#ef5350', width: 1.5 },
        itemStyle: { color: '#ef5350' }
      },
      {
        name: 'Flex Load',
        type: 'line',
        data: comparisonResult.value.marl?.steps?.map(s => s.actions?.flex_load?.[0] || 0) || [],
        smooth: true,
        lineStyle: { color: '#ab47bc', width: 1.5 },
        itemStyle: { color: '#ab47bc' }
      }
    ]
  }

  option.backgroundColor = 'transparent'
  chartInstance.setOption(option, true)
}

watch(activeChart, () => {
  if (comparisonResult.value) {
    renderChart()
  }
})

function resetPlayback() {
  currentPlaybackStep.value = 0
  emitPlaybackUpdate()
}

function prevStep() {
  if (currentPlaybackStep.value > 0) {
    currentPlaybackStep.value--
    emitPlaybackUpdate()
  }
}

function nextStep() {
  if (currentPlaybackStep.value < totalPlaybackSteps.value - 1) {
    currentPlaybackStep.value++
    emitPlaybackUpdate()
  }
}

function togglePlayback() {
  if (playing.value) {
    stopPlayback()
  } else {
    startPlayback()
  }
}

function startPlayback() {
  if (totalPlaybackSteps.value === 0) return
  playing.value = true
  playbackInterval = setInterval(() => {
    if (currentPlaybackStep.value >= totalPlaybackSteps.value - 1) {
      stopPlayback()
    } else {
      currentPlaybackStep.value++
      emitPlaybackUpdate()
    }
  }, 300)
}

function stopPlayback() {
  playing.value = false
  if (playbackInterval) {
    clearInterval(playbackInterval)
    playbackInterval = null
  }
}

function emitPlaybackUpdate() {
  emit('playbackUpdate', {
    step: currentPlaybackStep.value,
    marl: comparisonResult.value?.marl?.steps?.[currentPlaybackStep.value],
    baseline: comparisonResult.value?.baseline?.steps?.[currentPlaybackStep.value]
  })
}

function handleResize() {
  if (chartInstance) {
    chartInstance.resize()
  }
}

onMounted(() => {
  loadBaselines()
  window.addEventListener('resize', handleResize)
})

onUnmounted(() => {
  stopPlayback()
  window.removeEventListener('resize', handleResize)
  if (chartInstance) {
    chartInstance.dispose()
    chartInstance = null
  }
})
</script>

<style scoped>
.comparison-panel {
  background: rgba(15, 20, 40, 0.95);
  border: 1px solid #1e3a5f;
  border-radius: 8px;
  padding: 16px;
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.panel-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
}

.panel-title {
  font-size: 14px;
  font-weight: 600;
  color: #81d4fa;
}

.running-badge {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 11px;
  color: #66bb6a;
}

.pulse {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: #66bb6a;
  animation: pulse 1.5s infinite;
}

@keyframes pulse {
  0%, 100% { opacity: 1; transform: scale(1); }
  50% { opacity: 0.5; transform: scale(1.2); }
}

.config-section {
  display: flex;
  gap: 10px;
  align-items: center;
  flex-wrap: wrap;
  padding: 10px;
  background: rgba(30, 58, 95, 0.4);
  border-radius: 6px;
}

.config-row {
  display: flex;
  align-items: center;
  gap: 6px;
}

.config-label {
  font-size: 11px;
  color: #90a4ae;
  min-width: 60px;
}

.config-select,
.config-input {
  background: #0d1b2a;
  border: 1px solid #1e3a5f;
  border-radius: 4px;
  color: #e0e0e0;
  padding: 4px 8px;
  font-size: 11px;
  min-width: 100px;
}

.btn-run {
  margin-left: auto;
  padding: 8px 20px;
  background: linear-gradient(135deg, #1976d2, #42a5f5);
  color: white;
  border: none;
  border-radius: 4px;
  font-size: 12px;
  font-weight: 500;
  cursor: pointer;
  transition: all 0.2s;
}

.btn-run:hover:not(:disabled) {
  background: linear-gradient(135deg, #1565c0, #1e88e5);
}

.btn-run:disabled {
  opacity: 0.5;
  cursor: not-allowed;
}

.comparison-summary {
  padding: 12px;
  background: rgba(30, 58, 95, 0.3);
  border-radius: 6px;
}

.summary-grid {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 10px;
}

.summary-item {
  padding: 10px;
  border-radius: 4px;
  text-align: center;
}

.summary-item.marl {
  background: rgba(79, 195, 247, 0.1);
  border: 1px solid rgba(79, 195, 247, 0.3);
}

.summary-item.baseline {
  background: rgba(255, 167, 38, 0.1);
  border: 1px solid rgba(255, 167, 38, 0.3);
}

.summary-item.diff {
  background: rgba(76, 175, 80, 0.1);
  border: 1px solid rgba(76, 175, 80, 0.3);
}

.summary-item.diff.negative {
  background: rgba(244, 67, 54, 0.1);
  border: 1px solid rgba(244, 67, 54, 0.3);
}

.summary-label {
  display: block;
  font-size: 10px;
  color: #90a4ae;
  margin-bottom: 4px;
  text-transform: uppercase;
  letter-spacing: 0.5px;
}

.summary-value {
  font-size: 14px;
  font-weight: 600;
  color: #fff;
}

.chart-container {
  background: rgba(13, 27, 42, 0.8);
  border-radius: 6px;
  padding: 10px;
}

.chart-tabs {
  display: flex;
  gap: 4px;
  margin-bottom: 8px;
}

.chart-tab {
  flex: 1;
  padding: 6px 8px;
  background: transparent;
  border: 1px solid #1e3a5f;
  border-radius: 4px;
  color: #90a4ae;
  font-size: 11px;
  cursor: pointer;
  transition: all 0.2s;
}

.chart-tab:hover {
  background: rgba(30, 58, 95, 0.4);
}

.chart-tab.active {
  background: #1976d2;
  border-color: #1976d2;
  color: white;
}

.chart-area {
  height: 200px;
  width: 100%;
}

.playback-controls {
  padding: 10px;
  background: rgba(30, 58, 95, 0.4);
  border-radius: 6px;
}

.playback-info {
  display: flex;
  justify-content: space-around;
  font-size: 11px;
  color: #b0bec5;
  margin-bottom: 8px;
}

.playback-buttons {
  display: flex;
  justify-content: center;
  gap: 8px;
}

.playback-btn {
  width: 36px;
  height: 36px;
  background: #1e3a5f;
  border: 1px solid #2a4a7f;
  border-radius: 50%;
  color: white;
  font-size: 14px;
  cursor: pointer;
  transition: all 0.2s;
  display: flex;
  align-items: center;
  justify-content: center;
}

.playback-btn:hover:not(:disabled) {
  background: #2a4a7f;
}

.playback-btn:disabled {
  opacity: 0.4;
  cursor: not-allowed;
}

.playback-btn.play-btn {
  width: 44px;
  height: 44px;
  background: #1976d2;
  border-color: #1976d2;
  font-size: 18px;
}

.playback-btn.play-btn:hover:not(:disabled) {
  background: #1565c0;
}
</style>

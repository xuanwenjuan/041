<template>
  <div class="app-container">
    <header class="app-header">
      <div class="logo">
        <span class="logo-icon">⚡</span>
        <div class="logo-text">
          <h1>微电网调度数字孪生平台</h1>
          <p>Microgrid MARL Digital Twin</p>
        </div>
      </div>
      <div class="header-right">
        <div class="system-status">
          <span class="status-dot" :class="{ connected: systemConnected }"></span>
          <span>{{ systemConnected ? '系统在线' : '连接中...' }}</span>
        </div>
      </div>
    </header>

    <div class="main-content">
      <ControlPanel
        @statusUpdate="onStatusUpdate"
        @powerFlowUpdate="onPowerFlowUpdate"
        @simulationComplete="onSimulationComplete"
      />

      <div class="center-content">
        <div class="scene-wrapper">
          <MicrogridScene
            :powerFlow="currentPowerFlow"
            :topology="topology"
            :disconnectedLines="disconnectedLines"
            @lineClick="onLineClick"
          />
        </div>
        <div class="simulation-timeline" v-if="simulationSteps.length > 0">
          <div class="timeline-header">
            <span>仿真时间轴 ({{ simulationSteps.length }} 步)</span>
            <div class="timeline-controls">
              <button @click="prevStep" :disabled="timelineIndex <= 0">◀</button>
              <span>Step {{ timelineIndex + 1 }}</span>
              <button @click="nextStep" :disabled="timelineIndex >= simulationSteps.length - 1">▶</button>
              <button @click="toggleAutoPlay" class="play-btn">
                {{ autoPlaying ? '⏸' : '▶▶' }}
              </button>
            </div>
          </div>
          <div class="timeline-bar">
            <div
              class="timeline-progress"
              :style="{ width: ((timelineIndex + 1) / simulationSteps.length * 100) + '%' }"
            ></div>
          </div>
        </div>
      </div>

      <StatusPanel
        :powerFlow="currentPowerFlow"
        :status="trainingStatus"
        :currentStep="currentStep"
        :voltage="currentVoltage"
        :soc="currentSoc"
        :price="currentPrice"
        :solar="currentSolar"
        :reward="currentReward"
      />
      <div class="right-panels">
        <div class="panel-tabs">
          <button
            v-for="tab in rightPanelTabs"
            :key="tab.id"
            class="panel-tab"
            :class="{ active: activeRightPanel === tab.id }"
            @click="activeRightPanel = tab.id"
          >
            {{ tab.icon }} {{ tab.name }}
          </button>
        </div>
        <div class="panel-content">
          <ShapleyPieChart v-show="activeRightPanel === 'shapley'" ref="shapleyRef" />
          <HumanMachinePanel
            v-show="activeRightPanel === 'hmc'"
            @statusUpdate="onHMCStatusUpdate"
            @simulationComplete="onHMCSimulationComplete"
          />
          <StrategyComparisonPanel
            v-show="activeRightPanel === 'comparison'"
            @playbackUpdate="onPlaybackUpdate"
          />
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, onMounted, onUnmounted, computed } from 'vue'
import MicrogridScene from './components/MicrogridScene.vue'
import ControlPanel from './components/ControlPanel.vue'
import StatusPanel from './components/StatusPanel.vue'
import ShapleyPieChart from './components/ShapleyPieChart.vue'
import HumanMachinePanel from './components/HumanMachinePanel.vue'
import StrategyComparisonPanel from './components/StrategyComparisonPanel.vue'
import { systemAPI, faultAPI } from './api'

const topology = ref({ nodes: [], lines: [] })
const currentPowerFlow = ref({ nodes: [], lines: [] })
const trainingStatus = ref(null)
const simulationSteps = ref([])
const timelineIndex = ref(0)
const autoPlaying = ref(false)
const systemConnected = ref(false)
const disconnectedLines = ref([])
const shapleyRef = ref(null)
const activeRightPanel = ref('shapley')
const coordinatorStatus = ref(null)
let autoPlayInterval = null

const rightPanelTabs = [
  { id: 'shapley', name: 'Shapley', icon: '📊' },
  { id: 'hmc', name: '人机协同', icon: '🤝' },
  { id: 'comparison', name: '策略对比', icon: '⚖️' }
]

const currentStep = computed(() => {
  if (simulationSteps.value.length > 0) {
    return simulationSteps.value[timelineIndex.value]?.step || 0
  }
  return trainingStatus.value?.current_step || 0
})

const currentVoltage = computed(() => {
  if (simulationSteps.value.length > 0) {
    return simulationSteps.value[timelineIndex.value]?.voltage_pu || 1.0
  }
  const nodes = currentPowerFlow.value.nodes || []
  return nodes.length > 0 ? nodes[0].voltage : 1.0
})

const currentSoc = computed(() => {
  if (simulationSteps.value.length > 0) {
    return simulationSteps.value[timelineIndex.value]?.soc || 0.5
  }
  const bess = (currentPowerFlow.value.nodes || []).find(n => n.id === 'bess')
  return bess?.soc || 0.5
})

const currentPrice = computed(() => {
  if (simulationSteps.value.length > 0) {
    return simulationSteps.value[timelineIndex.value]?.electricity_price || 1.0
  }
  return 1.0
})

const currentSolar = computed(() => {
  if (simulationSteps.value.length > 0) {
    return simulationSteps.value[timelineIndex.value]?.solar_irradiance || 0.0
  }
  return 0.0
})

const currentReward = computed(() => {
  if (simulationSteps.value.length > 0) {
    const r = simulationSteps.value[timelineIndex.value]?.rewards
    return r ? (r.pv || 0) : 0
  }
  return 0
})

function onStatusUpdate(status) {
  trainingStatus.value = status
}

function onPowerFlowUpdate(data) {
  currentPowerFlow.value = data.power_flow
}

function onSimulationComplete(steps) {
  simulationSteps.value = steps
  timelineIndex.value = 0
  if (steps.length > 0) {
    applyStep(0)
  }
}

async function onLineClick(lineId) {
  const isDisconnected = disconnectedLines.value.includes(lineId)
  if (isDisconnected) {
    try {
      await faultAPI.restore(lineId)
      disconnectedLines.value = disconnectedLines.value.filter(l => l !== lineId)
    } catch (e) {
      console.error('Restore fault failed:', e)
    }
  } else {
    try {
      const res = await faultAPI.inject(lineId)
      if (res.data.status === 'fault_injected') {
        disconnectedLines.value = [...disconnectedLines.value, lineId]
      }
    } catch (e) {
      console.error('Inject fault failed:', e)
    }
  }
}

function onHMCStatusUpdate(status) {
  coordinatorStatus.value = status
}

function onHMCSimulationComplete(steps) {
  simulationSteps.value = steps
  timelineIndex.value = 0
  if (steps.length > 0) {
    applyStep(0)
  }
}

function onPlaybackUpdate(data) {
  if (data.marl && data.marl.power_flow) {
    currentPowerFlow.value = data.marl.power_flow
  }
}

function applyStep(idx) {
  const step = simulationSteps.value[idx]
  if (step && step.power_flow) {
    currentPowerFlow.value = step.power_flow
  }
}

function prevStep() {
  if (timelineIndex.value > 0) {
    timelineIndex.value--
    applyStep(timelineIndex.value)
  }
}

function nextStep() {
  if (timelineIndex.value < simulationSteps.value.length - 1) {
    timelineIndex.value++
    applyStep(timelineIndex.value)
  } else {
    timelineIndex.value = 0
    applyStep(0)
  }
}

function toggleAutoPlay() {
  if (autoPlaying.value) {
    stopAutoPlay()
  } else {
    startAutoPlay()
  }
}

function startAutoPlay() {
  if (simulationSteps.value.length === 0) return
  autoPlaying.value = true
  autoPlayInterval = setInterval(() => {
    nextStep()
  }, 300)
}

function stopAutoPlay() {
  autoPlaying.value = false
  if (autoPlayInterval) {
    clearInterval(autoPlayInterval)
    autoPlayInterval = null
  }
}

async function initTopology() {
  try {
    const res = await systemAPI.topology()
    topology.value = res.data
    currentPowerFlow.value = {
      nodes: res.data.nodes.map(n => ({
        id: n.id, type: n.type, power: 0, voltage: 1.0,
        soc: n.type === 'bess' ? 0.5 : undefined
      })),
      lines: res.data.lines.map(l => ({ ...l, power: 0 }))
    }
    systemConnected.value = true
  } catch (e) {
    console.error('Failed to load topology:', e)
    setTimeout(initTopology, 3000)
  }
}

async function checkConnection() {
  try {
    const res = await systemAPI.status()
    systemConnected.value = res.data.influxdb_connected || res.data.minio_connected || true
  } catch (e) {
    systemConnected.value = false
  }
}

let checkInterval = null

onMounted(() => {
  initTopology()
  checkInterval = setInterval(checkConnection, 10000)
})

onUnmounted(() => {
  stopAutoPlay()
  if (checkInterval) clearInterval(checkInterval)
})
</script>

<style scoped>
.app-container {
  width: 100%;
  height: 100%;
  display: flex;
  flex-direction: column;
}

.app-header {
  height: 60px;
  background: linear-gradient(135deg, #0d1b2a, #1b263b);
  border-bottom: 1px solid #1e3a5f;
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 0 24px;
  flex-shrink: 0;
}

.logo {
  display: flex;
  align-items: center;
  gap: 12px;
}

.logo-icon {
  font-size: 32px;
}

.logo-text h1 {
  font-size: 18px;
  color: #4fc3f7;
  font-weight: 600;
  letter-spacing: 0.5px;
}

.logo-text p {
  font-size: 11px;
  color: #546e7a;
  letter-spacing: 1px;
  text-transform: uppercase;
}

.header-right {
  display: flex;
  align-items: center;
  gap: 20px;
}

.system-status {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 13px;
  color: #b0bec5;
}

.status-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: #546e7a;
  animation: pulse 2s infinite;
}

.status-dot.connected {
  background: #66bb6a;
  box-shadow: 0 0 8px #66bb6a;
}

@keyframes pulse {
  0%, 100% { opacity: 1; }
  50% { opacity: 0.5; }
}

.main-content {
  flex: 1;
  display: flex;
  overflow: hidden;
}

.center-content {
  flex: 1;
  display: flex;
  flex-direction: column;
  position: relative;
  min-width: 0;
}

.scene-wrapper {
  flex: 1;
  position: relative;
}

.simulation-timeline {
  background: rgba(15, 20, 40, 0.95);
  border-top: 1px solid #1e3a5f;
  padding: 12px 20px;
  flex-shrink: 0;
}

.timeline-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 8px;
  font-size: 12px;
  color: #81d4fa;
}

.timeline-controls {
  display: flex;
  align-items: center;
  gap: 8px;
}

.timeline-controls button {
  width: 28px;
  height: 28px;
  background: #1e3a5f;
  border: 1px solid #2a4a7f;
  border-radius: 4px;
  color: #fff;
  cursor: pointer;
  font-size: 11px;
  display: flex;
  align-items: center;
  justify-content: center;
}

.timeline-controls button:hover:not(:disabled) {
  background: #2a4a7f;
}

.timeline-controls button:disabled {
  opacity: 0.4;
  cursor: not-allowed;
}

.play-btn {
  width: auto !important;
  padding: 0 12px !important;
  background: #1976d2 !important;
}

.play-btn:hover {
  background: #1565c0 !important;
}

.timeline-controls span {
  color: #b0bec5;
  font-weight: 500;
  min-width: 60px;
  text-align: center;
}

.timeline-bar {
  height: 6px;
  background: #0d1b2a;
  border-radius: 3px;
  overflow: hidden;
}

.timeline-progress {
  height: 100%;
  background: linear-gradient(90deg, #1976d2, #4fc3f7);
  border-radius: 3px;
  transition: width 0.2s;
}

.right-panels {
  width: 340px;
  background: rgba(15, 20, 40, 0.95);
  border-left: 1px solid #1e3a5f;
  display: flex;
  flex-direction: column;
  overflow: hidden;
}

.panel-tabs {
  display: flex;
  border-bottom: 1px solid #1e3a5f;
  flex-shrink: 0;
}

.panel-tab {
  flex: 1;
  padding: 10px 8px;
  background: transparent;
  border: none;
  color: #90a4ae;
  font-size: 11px;
  font-weight: 500;
  cursor: pointer;
  transition: all 0.2s;
  border-bottom: 2px solid transparent;
}

.panel-tab:hover {
  background: rgba(30, 58, 95, 0.4);
  color: #e0e0e0;
}

.panel-tab.active {
  color: #4fc3f7;
  border-bottom-color: #4fc3f7;
  background: rgba(79, 195, 247, 0.1);
}

.panel-content {
  flex: 1;
  overflow-y: auto;
  padding: 12px;
}
</style>

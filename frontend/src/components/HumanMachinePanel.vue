<template>
  <div class="hm-panel">
    <div class="panel-header">
      <span class="panel-title">🤝 人机协同调度</span>
      <span class="mode-badge" :class="operationMode">
        {{ modeLabel }}
      </span>
    </div>

    <div class="agent-list">
      <div
        v-for="agent in agentList"
        :key="agent.id"
        class="agent-row"
        :class="{ locked: agent.locked }"
      >
        <div class="agent-info">
          <span class="agent-icon">{{ agent.icon }}</span>
          <div class="agent-meta">
            <span class="agent-name">{{ agent.name }}</span>
            <span class="control-source" :class="agent.locked ? 'manual' : 'ai'">
              {{ agent.locked ? '手动遥调' : 'AI策略' }}
            </span>
          </div>
        </div>

        <div class="agent-controls">
          <div class="toggle-wrapper">
            <label class="toggle-label">
              <input
                type="checkbox"
                :checked="agent.locked"
                @change="toggleAgentLock(agent.id, agent.locked)"
              />
              <span class="toggle-slider"></span>
            </label>
            <span class="toggle-text">{{ agent.locked ? '锁定' : '解锁' }}</span>
          </div>

          <div v-if="agent.locked" class="manual-control">
            <input
              type="range"
              :min="agent.min"
              :max="agent.max"
              step="0.01"
              :value="agent.manualAction"
              @input="onSliderChange(agent.id, $event)"
              @change="onSliderCommit(agent.id, $event)"
              class="action-slider"
            />
            <span class="slider-value">
              {{ formatValue(agent.id, agent.manualAction) }}
            </span>
          </div>
        </div>
      </div>
    </div>

    <div class="panel-actions">
      <button
        class="btn btn-simulate"
        @click="runSemiAutoSimulation"
        :disabled="simulating"
      >
        {{ simulating ? '仿真中...' : '运行半自动化仿真' }}
      </button>
      <button
        class="btn btn-apply"
        @click="applyToInference"
        :disabled="!anyLocked"
      >
        应用到实时推理
      </button>
    </div>

    <div v-if="simulationResult" class="simulation-result">
      <div class="result-header">
        <span>仿真结果</span>
        <span class="result-mode">模式: {{ simulationResult.operation_mode }}</span>
      </div>
      <div class="result-stats">
        <div class="stat-item">
          <span class="stat-label">累计奖励</span>
          <span class="stat-value">{{ totalReward.toFixed(1) }}</span>
        </div>
        <div class="stat-item">
          <span class="stat-label">步数</span>
          <span class="stat-value">{{ simulationResult.steps.length }}</span>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, computed, onMounted } from 'vue'
import { coordinatorAPI } from '../api'

const emit = defineEmits(['statusUpdate', 'simulationComplete'])

const coordinatorStatus = ref({
  operation_mode: 'auto',
  locked_agents: {}
})
const agentList = ref([
  { id: 'pv', name: '光伏发电', icon: '☀️', min: 0, max: 1, locked: false, manualAction: 0.5 },
  { id: 'bess', name: '储能系统', icon: '🔋', min: -1, max: 1, locked: false, manualAction: 0.0 },
  { id: 'diesel', name: '柴油发电机', icon: '⚙️', min: 0, max: 1, locked: false, manualAction: 0.5 },
  { id: 'flex_load', name: '柔性负荷', icon: '🏠', min: 0, max: 1, locked: false, manualAction: 0.5 }
])
const simulating = ref(false)
const simulationResult = ref(null)
const loading = ref(false)

const operationMode = computed(() => coordinatorStatus.value.operation_mode || 'auto')
const modeLabel = computed(() => {
  const labels = { auto: '全自动', semi_auto: '半自动', manual: '全手动' }
  return labels[operationMode.value] || '全自动'
})
const anyLocked = computed(() => agentList.value.some(a => a.locked))
const totalReward = computed(() => {
  if (!simulationResult.value) return 0
  return simulationResult.value.steps.reduce((sum, s) => sum + (s.rewards?.pv || 0), 0)
})

function formatValue(agentId, value) {
  if (agentId === 'bess') {
    const kw = value * 500
    return kw > 0 ? `放电 ${kw.toFixed(0)}kW` : kw < 0 ? `充电 ${Math.abs(kw).toFixed(0)}kW` : '待机'
  }
  return `${(value * 100).toFixed(0)}%`
}

async function loadStatus() {
  try {
    const res = await coordinatorAPI.status()
    coordinatorStatus.value = res.data
    for (const agent of agentList.value) {
      const status = res.data.locked_agents?.[agent.id]
      if (status) {
        agent.locked = status.locked
        if (status.manual_action && status.manual_action.length > 0) {
          agent.manualAction = status.manual_action[0]
        }
      }
    }
  } catch (e) {
    console.error('Load coordinator status failed:', e)
  }
}

async function toggleAgentLock(agentId, currentlyLocked) {
  loading.value = true
  try {
    if (currentlyLocked) {
      await coordinatorAPI.unlockAgent(agentId)
    } else {
      const agent = agentList.value.find(a => a.id === agentId)
      await coordinatorAPI.lockAgent(agentId, [agent.manualAction])
    }
    await loadStatus()
    emit('statusUpdate', coordinatorStatus.value)
  } catch (e) {
    console.error('Toggle lock failed:', e)
  } finally {
    loading.value = false
  }
}

function onSliderChange(agentId, event) {
  const value = parseFloat(event.target.value)
  const agent = agentList.value.find(a => a.id === agentId)
  if (agent) agent.manualAction = value
}

async function onSliderCommit(agentId, event) {
  const value = parseFloat(event.target.value)
  try {
    await coordinatorAPI.setAction(agentId, [value])
  } catch (e) {
    console.error('Set manual action failed:', e)
  }
}

async function runSemiAutoSimulation() {
  simulating.value = true
  try {
    const res = await coordinatorAPI.simulate(48)
    simulationResult.value = res.data
    emit('simulationComplete', res.data.steps)
  } catch (e) {
    console.error('Semi-auto simulation failed:', e)
  } finally {
    simulating.value = false
  }
}

function applyToInference() {
  emit('statusUpdate', coordinatorStatus.value)
}

onMounted(() => {
  loadStatus()
})
</script>

<style scoped>
.hm-panel {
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

.mode-badge {
  padding: 4px 12px;
  border-radius: 12px;
  font-size: 11px;
  font-weight: 600;
  background: #1e3a5f;
  color: #b0bec5;
}

.mode-badge.auto {
  background: rgba(76, 175, 80, 0.2);
  color: #66bb6a;
}

.mode-badge.semi_auto {
  background: rgba(255, 152, 0, 0.2);
  color: #ffa726;
}

.mode-badge.manual {
  background: rgba(244, 67, 54, 0.2);
  color: #ef5350;
}

.agent-list {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.agent-row {
  background: rgba(30, 58, 95, 0.4);
  border: 1px solid transparent;
  border-radius: 6px;
  padding: 10px 12px;
  transition: all 0.2s;
}

.agent-row.locked {
  background: rgba(255, 152, 0, 0.1);
  border-color: #ffa726;
}

.agent-info {
  display: flex;
  align-items: center;
  gap: 10px;
  margin-bottom: 8px;
}

.agent-icon {
  font-size: 20px;
}

.agent-meta {
  display: flex;
  flex-direction: column;
}

.agent-name {
  font-size: 13px;
  font-weight: 500;
  color: #e0e0e0;
}

.control-source {
  font-size: 10px;
  text-transform: uppercase;
  letter-spacing: 0.5px;
}

.control-source.ai {
  color: #66bb6a;
}

.control-source.manual {
  color: #ffa726;
}

.agent-controls {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.toggle-wrapper {
  display: flex;
  align-items: center;
  gap: 8px;
}

.toggle-label {
  position: relative;
  width: 36px;
  height: 18px;
  display: inline-block;
}

.toggle-label input {
  opacity: 0;
  width: 0;
  height: 0;
}

.toggle-slider {
  position: absolute;
  cursor: pointer;
  inset: 0;
  background: #37474f;
  transition: 0.3s;
  border-radius: 18px;
}

.toggle-slider:before {
  position: absolute;
  content: "";
  height: 14px;
  width: 14px;
  left: 2px;
  bottom: 2px;
  background: white;
  transition: 0.3s;
  border-radius: 50%;
}

input:checked + .toggle-slider {
  background: #ffa726;
}

input:checked + .toggle-slider:before {
  transform: translateX(18px);
}

.toggle-text {
  font-size: 11px;
  color: #90a4ae;
}

.manual-control {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 6px 8px;
  background: rgba(0, 0, 0, 0.3);
  border-radius: 4px;
}

.action-slider {
  flex: 1;
  height: 4px;
  -webkit-appearance: none;
  background: #1e3a5f;
  border-radius: 2px;
  outline: none;
}

.action-slider::-webkit-slider-thumb {
  -webkit-appearance: none;
  width: 14px;
  height: 14px;
  background: #ffa726;
  border-radius: 50%;
  cursor: pointer;
}

.slider-value {
  font-size: 11px;
  color: #ffa726;
  min-width: 90px;
  text-align: right;
  font-weight: 500;
}

.panel-actions {
  display: flex;
  gap: 8px;
}

.btn {
  flex: 1;
  padding: 10px;
  border: none;
  border-radius: 4px;
  font-size: 12px;
  font-weight: 500;
  cursor: pointer;
  transition: all 0.2s;
}

.btn:disabled {
  opacity: 0.5;
  cursor: not-allowed;
}

.btn-simulate {
  background: #1976d2;
  color: white;
}

.btn-simulate:hover:not(:disabled) {
  background: #1565c0;
}

.btn-apply {
  background: #388e3c;
  color: white;
}

.btn-apply:hover:not(:disabled) {
  background: #2e7d32;
}

.simulation-result {
  margin-top: 8px;
  border-top: 1px solid #1e3a5f;
  padding-top: 12px;
}

.result-header {
  display: flex;
  justify-content: space-between;
  font-size: 12px;
  color: #81d4fa;
  margin-bottom: 8px;
}

.result-mode {
  color: #90a4ae;
}

.result-stats {
  display: flex;
  gap: 16px;
}

.stat-item {
  flex: 1;
  background: rgba(30, 58, 95, 0.4);
  padding: 8px;
  border-radius: 4px;
  text-align: center;
}

.stat-label {
  display: block;
  font-size: 10px;
  color: #90a4ae;
  margin-bottom: 4px;
}

.stat-value {
  font-size: 16px;
  font-weight: 600;
  color: #fff;
}
</style>

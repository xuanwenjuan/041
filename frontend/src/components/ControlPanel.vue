<template>
  <div class="control-panel">
    <div class="panel-header">
      <h3>控制面板</h3>
    </div>

    <div class="section">
      <h4>训练控制</h4>
      <div class="row">
        <label>训练轮数:</label>
        <input type="number" v-model.number="episodes" :min="10" :max="100000" />
      </div>
      <div class="row">
        <label>保存间隔:</label>
        <input type="number" v-model.number="saveInterval" :min="10" :max="1000" />
      </div>
      <div class="btn-group">
        <button class="btn btn-primary" @click="startTraining" :disabled="status?.is_training">
          {{ status?.is_training ? '训练中...' : '开始训练' }}
        </button>
        <button class="btn btn-warning" @click="pauseTraining"
                :disabled="!status?.is_training || status?.is_paused">
          暂停
        </button>
        <button class="btn btn-info" @click="resumeTraining"
                :disabled="!status?.is_paused">
          继续
        </button>
        <button class="btn btn-danger" @click="stopTraining" :disabled="!status?.is_training">
          停止
        </button>
      </div>
    </div>

    <div class="section">
      <h4>仿真控制</h4>
      <div class="row">
        <label>仿真步数:</label>
        <input type="number" v-model.number="simSteps" :min="1" :max="1000" />
      </div>
      <div class="btn-group">
        <button class="btn btn-primary" @click="runSimulation">运行仿真</button>
        <button class="btn btn-info" @click="toggleRealtime">
          {{ realtimeOn ? '停止实时' : '实时流' }}
        </button>
      </div>
    </div>

    <div class="section">
      <h4>模型管理</h4>
      <div class="btn-group">
        <button class="btn btn-secondary" @click="refreshModels">刷新列表</button>
      </div>
      <div class="model-list" v-if="models.length > 0">
        <div v-for="model in models.slice(0, 10)" :key="model.name" class="model-item">
          <span class="model-name">{{ model.name }}</span>
          <span class="model-size">{{ formatSize(model.size) }}</span>
        </div>
      </div>
      <div v-else class="empty">暂无模型文件</div>
    </div>
  </div>
</template>

<script setup>
import { ref, onMounted, onUnmounted } from 'vue'
import { trainingAPI, modelAPI, getRealtimeWebSocket } from '../api'

const emit = defineEmits(['statusUpdate', 'powerFlowUpdate', 'simulationComplete'])

const episodes = ref(1000)
const saveInterval = ref(100)
const simSteps = ref(24)
const status = ref(null)
const models = ref([])
const realtimeOn = ref(false)
let statusInterval = null
let ws = null

function formatSize(bytes) {
  if (bytes < 1024) return bytes + ' B'
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB'
  return (bytes / (1024 * 1024)).toFixed(2) + ' MB'
}

async function updateStatus() {
  try {
    const res = await trainingAPI.status()
    status.value = res.data
    emit('statusUpdate', res.data)
  } catch (e) {
    console.error('Status update error:', e)
  }
}

async function startTraining() {
  try {
    const res = await trainingAPI.start(episodes.value, saveInterval.value)
    status.value = res.data
  } catch (e) {
    alert('启动训练失败: ' + (e.response?.data?.detail || e.message))
  }
}

async function pauseTraining() {
  try {
    const res = await trainingAPI.pause()
    status.value = res.data
  } catch (e) {
    console.error(e)
  }
}

async function resumeTraining() {
  try {
    const res = await trainingAPI.resume()
    status.value = res.data
  } catch (e) {
    console.error(e)
  }
}

async function stopTraining() {
  try {
    const res = await trainingAPI.stop()
    status.value = res.data
  } catch (e) {
    console.error(e)
  }
}

async function runSimulation() {
  try {
    const res = await trainingAPI.simulate(simSteps.value)
    emit('simulationComplete', res.data.steps)
  } catch (e) {
    alert('仿真失败: ' + (e.response?.data?.detail || e.message))
  }
}

async function refreshModels() {
  try {
    const res = await modelAPI.list()
    models.value = res.data.models
  } catch (e) {
    console.error(e)
  }
}

function toggleRealtime() {
  if (realtimeOn.value) {
    stopRealtime()
  } else {
    startRealtime()
  }
}

function startRealtime() {
  try {
    ws = getRealtimeWebSocket()
    ws.onmessage = (event) => {
      const data = JSON.parse(event.data)
      if (data.power_flow) {
        emit('powerFlowUpdate', data)
      }
    }
    ws.onclose = () => {
      realtimeOn.value = false
    }
    realtimeOn.value = true
  } catch (e) {
    console.error('WebSocket error:', e)
    realtimeOn.value = false
  }
}

function stopRealtime() {
  if (ws) {
    ws.close()
    ws = null
  }
  realtimeOn.value = false
}

onMounted(() => {
  updateStatus()
  refreshModels()
  statusInterval = setInterval(updateStatus, 2000)
})

onUnmounted(() => {
  if (statusInterval) clearInterval(statusInterval)
  stopRealtime()
})
</script>

<style scoped>
.control-panel {
  width: 280px;
  background: rgba(15, 20, 40, 0.95);
  border-right: 1px solid #1e3a5f;
  display: flex;
  flex-direction: column;
  overflow-y: auto;
}

.panel-header {
  padding: 16px;
  background: linear-gradient(135deg, #1e3a5f, #0d1b2a);
  border-bottom: 1px solid #1e3a5f;
}

.panel-header h3 {
  font-size: 16px;
  color: #4fc3f7;
}

.section {
  padding: 16px;
  border-bottom: 1px solid #1e3a5f;
}

.section h4 {
  font-size: 13px;
  color: #81d4fa;
  margin-bottom: 12px;
  text-transform: uppercase;
  letter-spacing: 0.5px;
}

.row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 10px;
}

.row label {
  font-size: 12px;
  color: #b0bec5;
}

.row input {
  width: 100px;
  padding: 4px 8px;
  background: #0d1b2a;
  border: 1px solid #1e3a5f;
  border-radius: 4px;
  color: #fff;
  font-size: 12px;
}

.btn-group {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 8px;
}

.btn {
  padding: 6px 12px;
  border: none;
  border-radius: 4px;
  font-size: 12px;
  cursor: pointer;
  font-weight: 500;
  transition: all 0.2s;
}

.btn:disabled {
  opacity: 0.5;
  cursor: not-allowed;
}

.btn-primary { background: #1976d2; color: #fff; }
.btn-primary:hover:not(:disabled) { background: #1565c0; }

.btn-warning { background: #f57c00; color: #fff; }
.btn-warning:hover:not(:disabled) { background: #ef6c00; }

.btn-info { background: #0097a7; color: #fff; }
.btn-info:hover:not(:disabled) { background: #00838f; }

.btn-danger { background: #c62828; color: #fff; }
.btn-danger:hover:not(:disabled) { background: #b71c1c; }

.btn-secondary { background: #455a64; color: #fff; }
.btn-secondary:hover:not(:disabled) { background: #37474f; }

.model-list {
  margin-top: 10px;
  max-height: 150px;
  overflow-y: auto;
}

.model-item {
  display: flex;
  justify-content: space-between;
  padding: 6px 8px;
  background: #0d1b2a;
  border-radius: 4px;
  margin-bottom: 4px;
  font-size: 11px;
}

.model-name {
  color: #81d4fa;
  flex: 1;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  margin-right: 8px;
}

.model-size {
  color: #78909c;
}

.empty {
  color: #546e7a;
  font-size: 12px;
  text-align: center;
  padding: 16px;
}
</style>

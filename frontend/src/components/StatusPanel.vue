<template>
  <div class="status-panel">
    <div class="panel-header">
      <h3>实时状态</h3>
      <span class="step-badge">Step: {{ currentStep }}</span>
    </div>

    <div class="metrics-grid">
      <div class="metric-card voltage">
        <div class="metric-label">电压标幺值</div>
        <div class="metric-value">{{ voltage.toFixed(4) }} pu</div>
        <div class="metric-bar">
          <div class="bar-fill" :style="{ width: voltageBarWidth + '%', background: voltageColor }"></div>
        </div>
      </div>

      <div class="metric-card soc">
        <div class="metric-label">储能SOC</div>
        <div class="metric-value">{{ (soc * 100).toFixed(1) }}%</div>
        <div class="metric-bar">
          <div class="bar-fill" :style="{ width: soc * 100 + '%', background: '#00CED1' }"></div>
        </div>
      </div>

      <div class="metric-card price">
        <div class="metric-label">实时电价</div>
        <div class="metric-value">{{ price.toFixed(2) }} 元/kWh</div>
      </div>

      <div class="metric-card solar">
        <div class="metric-label">光照强度</div>
        <div class="metric-value">{{ (solar * 100).toFixed(1) }}%</div>
        <div class="metric-bar">
          <div class="bar-fill" :style="{ width: solar * 100 + '%', background: '#FFD700' }"></div>
        </div>
      </div>
    </div>

    <div class="section">
      <h4>节点功率 (kW)</h4>
      <div class="power-list">
        <div class="power-item" v-for="node in powerNodes" :key="node.id">
          <div class="power-label">
            <span class="power-dot" :style="{ background: node.color }"></span>
            {{ node.label }}
          </div>
          <div class="power-value" :class="{ positive: node.power > 0, negative: node.power < 0 }">
            {{ node.power > 0 ? '+' : '' }}{{ node.power.toFixed(1) }}
          </div>
        </div>
      </div>
    </div>

    <div class="section">
      <h4>训练统计</h4>
      <div class="stats-row">
        <span class="stats-label">状态:</span>
        <span class="stats-value" :class="trainingStatusClass">{{ trainingStatusText }}</span>
      </div>
      <div class="stats-row" v-if="status?.current_episode !== undefined">
        <span class="stats-label">当前轮次:</span>
        <span class="stats-value">{{ status.current_episode }}</span>
      </div>
      <div class="stats-row" v-if="status?.current_step !== undefined">
        <span class="stats-label">当前步数:</span>
        <span class="stats-value">{{ status.current_step }}</span>
      </div>
      <div class="stats-row" v-if="recentReward !== null">
        <span class="stats-label">最近奖励:</span>
        <span class="stats-value reward">{{ recentReward.toFixed(2) }}</span>
      </div>
    </div>

    <div class="legend">
      <h4>图例说明</h4>
      <div class="legend-items">
        <div class="legend-item">
          <span class="legend-dot" style="background: #32CD32"></span>
          <span>功率平衡</span>
        </div>
        <div class="legend-item">
          <span class="legend-dot" style="background: #FFD700"></span>
          <span>发电出力</span>
        </div>
        <div class="legend-item">
          <span class="legend-dot" style="background: #FF6347"></span>
          <span>负荷消耗</span>
        </div>
        <div class="legend-item">
          <span class="legend-dot" style="background: #4169E1"></span>
          <span>电网交互</span>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { computed, ref, watch } from 'vue'

const props = defineProps({
  powerFlow: {
    type: Object,
    default: () => ({ nodes: [], lines: [] })
  },
  status: {
    type: Object,
    default: null
  },
  currentStep: {
    type: Number,
    default: 0
  },
  voltage: {
    type: Number,
    default: 1.0
  },
  soc: {
    type: Number,
    default: 0.5
  },
  price: {
    type: Number,
    default: 1.0
  },
  solar: {
    type: Number,
    default: 0.0
  },
  reward: {
    type: Number,
    default: 0.0
  }
})

const NODE_LABELS = {
  pv: '光伏',
  bess: '储能',
  diesel: '柴油机',
  flex_load: '柔性负荷',
  grid: '大电网',
  bus: '母线'
}

const NODE_COLORS = {
  pv: '#FFD700',
  bess: '#00CED1',
  diesel: '#808080',
  load: '#FF6347',
  flex_load: '#FF6347',
  grid: '#4169E1',
  bus: '#32CD32'
}

const powerNodes = computed(() => {
  const nodes = props.powerFlow?.nodes || []
  return nodes.map(n => ({
    id: n.id,
    label: NODE_LABELS[n.id] || n.id,
    power: n.power || 0,
    color: NODE_COLORS[n.type] || NODE_COLORS[n.id] || '#888'
  }))
})

const voltageBarWidth = computed(() => {
  return Math.max(0, Math.min(100, ((props.voltage - 0.9) / 0.2) * 100))
})

const voltageColor = computed(() => {
  if (props.voltage < 0.92 || props.voltage > 1.08) return '#c62828'
  if (props.voltage < 0.95 || props.voltage > 1.05) return '#f57c00'
  return '#32CD32'
})

const trainingStatusText = computed(() => {
  if (!props.status) return '未启动'
  if (props.status.is_paused) return '已暂停'
  if (props.status.is_training) return '训练中'
  return '空闲'
})

const trainingStatusClass = computed(() => {
  if (!props.status) return ''
  if (props.status.is_paused) return 'paused'
  if (props.status.is_training) return 'training'
  return 'idle'
})

const recentReward = computed(() => {
  if (!props.status?.recent_rewards?.length) return null
  const rewards = props.status.recent_rewards
  return rewards[rewards.length - 1]
})
</script>

<style scoped>
.status-panel {
  width: 280px;
  background: rgba(15, 20, 40, 0.95);
  border-left: 1px solid #1e3a5f;
  display: flex;
  flex-direction: column;
  overflow-y: auto;
}

.panel-header {
  padding: 16px;
  background: linear-gradient(135deg, #1e3a5f, #0d1b2a);
  border-bottom: 1px solid #1e3a5f;
  display: flex;
  justify-content: space-between;
  align-items: center;
}

.panel-header h3 {
  font-size: 16px;
  color: #4fc3f7;
}

.step-badge {
  padding: 4px 10px;
  background: #1976d2;
  border-radius: 12px;
  font-size: 11px;
  font-weight: bold;
}

.metrics-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 8px;
  padding: 12px;
}

.metric-card {
  background: #0d1b2a;
  border-radius: 8px;
  padding: 10px;
  border: 1px solid #1e3a5f;
}

.metric-label {
  font-size: 10px;
  color: #78909c;
  text-transform: uppercase;
  margin-bottom: 4px;
}

.metric-value {
  font-size: 16px;
  font-weight: bold;
  color: #fff;
  margin-bottom: 6px;
}

.metric-bar {
  height: 4px;
  background: #1a2744;
  border-radius: 2px;
  overflow: hidden;
}

.bar-fill {
  height: 100%;
  border-radius: 2px;
  transition: width 0.3s;
}

.section {
  padding: 12px 16px;
  border-top: 1px solid #1e3a5f;
}

.section h4 {
  font-size: 12px;
  color: #81d4fa;
  margin-bottom: 10px;
  text-transform: uppercase;
  letter-spacing: 0.5px;
}

.power-list {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.power-item {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 6px 8px;
  background: #0d1b2a;
  border-radius: 4px;
}

.power-label {
  display: flex;
  align-items: center;
  font-size: 12px;
  color: #b0bec5;
}

.power-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  margin-right: 8px;
}

.power-value {
  font-size: 12px;
  font-weight: bold;
  font-family: monospace;
}

.power-value.positive { color: #66bb6a; }
.power-value.negative { color: #ef5350; }

.stats-row {
  display: flex;
  justify-content: space-between;
  padding: 6px 0;
  font-size: 12px;
}

.stats-label {
  color: #78909c;
}

.stats-value {
  color: #fff;
  font-weight: 500;
}

.stats-value.training { color: #66bb6a; }
.stats-value.paused { color: #ffa726; }
.stats-value.idle { color: #78909c; }
.stats-value.reward { color: #4fc3f7; font-family: monospace; }

.legend {
  padding: 12px 16px;
  border-top: 1px solid #1e3a5f;
  margin-top: auto;
}

.legend h4 {
  font-size: 11px;
  color: #78909c;
  margin-bottom: 8px;
  text-transform: uppercase;
}

.legend-items {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
}

.legend-item {
  display: flex;
  align-items: center;
  font-size: 11px;
  color: #b0bec5;
}

.legend-dot {
  width: 10px;
  height: 10px;
  border-radius: 2px;
  margin-right: 5px;
}
</style>

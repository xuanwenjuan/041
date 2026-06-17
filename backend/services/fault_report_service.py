import io
import os
import tempfile
from datetime import datetime
from typing import Dict, List, Any, Optional
import numpy as np

from ..environment import FaultInjectionEnv
from ..algorithms import MAPPO
from ..config import settings


class FaultReportGenerator:
    def __init__(self):
        self._matplotlib = None
        self._Figure = None

    def _ensure_matplotlib(self):
        if self._matplotlib is None:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            from matplotlib.figure import Figure
            self._matplotlib = plt
            self._Figure = Figure

    def generate_report(self, fault_env: FaultInjectionEnv, mappo: MAPPO,
                        line_id: str, fault_result: Dict[str, Any]) -> bytes:
        self._ensure_matplotlib()
        plt = self._matplotlib

        obs, info = fault_env.reset(seed=42)
        pre_fault_steps = self._run_pre_fault(fault_env, mappo, 12)

        fault_result = fault_env.inject_fault(line_id)

        post_fault_steps = self._run_post_fault(fault_env, mappo, 24)

        transient = fault_result.get("transient_steps", [])

        fault_env.restore_fault(line_id)

        with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as tmp:
            tmp_path = tmp.name

        try:
            fig, axes = plt.subplots(3, 2, figsize=(14, 10))
            fig.suptitle(f"N-1 Fault Analysis Report: Line {line_id} Disconnection",
                         fontsize=14, fontweight='bold')

            ax_freq = axes[0, 0]
            if transient:
                times = [s["time_s"] for s in transient]
                freqs = [s["frequency"] for s in transient]
                ax_freq.plot(times, freqs, 'b-', linewidth=1.5, label='Frequency')
                ax_freq.axhline(y=50.0, color='g', linestyle='--', alpha=0.7, label='Nominal (50Hz)')
                ax_freq.axhline(y=49.5, color='r', linestyle=':', alpha=0.7, label='Lower limit (49.5Hz)')
                ax_freq.axhline(y=50.5, color='r', linestyle=':', alpha=0.7, label='Upper limit (50.5Hz)')
                ax_freq.fill_between(times, 49.5, 50.5, alpha=0.1, color='green')
            ax_freq.set_title('Frequency Transient Response')
            ax_freq.set_xlabel('Time (s)')
            ax_freq.set_ylabel('Frequency (Hz)')
            ax_freq.legend(fontsize=8)
            ax_freq.grid(True, alpha=0.3)

            ax_rocof = axes[0, 1]
            if transient:
                rocofs = [s["rocof"] for s in transient]
                ax_rocof.plot(times, rocofs, 'r-', linewidth=1.5)
                ax_rocof.axhline(y=0, color='k', linestyle='-', alpha=0.3)
            ax_rocof.set_title('Rate of Change of Frequency (RoCoF)')
            ax_rocof.set_xlabel('Time (s)')
            ax_rocof.set_ylabel('RoCoF (Hz/s)')
            ax_rocof.grid(True, alpha=0.3)

            ax_power = axes[1, 0]
            all_steps = pre_fault_steps + post_fault_steps
            if all_steps:
                step_nums = list(range(len(all_steps)))
                pv_p = [s.get("pv_output", 0) for s in all_steps]
                diesel_p = [s.get("diesel_output", 0) for s in all_steps]
                grid_p = [s.get("grid_power", 0) for s in all_steps]
                load_p = [s.get("total_load", 0) for s in all_steps]
                ax_power.plot(step_nums, pv_p, 'y-', label='PV', linewidth=1.2)
                ax_power.plot(step_nums, diesel_p, 'gray', label='Diesel', linewidth=1.2)
                ax_power.plot(step_nums, grid_p, 'b-', label='Grid', linewidth=1.2)
                ax_power.plot(step_nums, load_p, 'r--', label='Load', linewidth=1.2)
                fault_idx = len(pre_fault_steps)
                ax_power.axvline(x=fault_idx, color='red', linestyle='--', alpha=0.7, label='Fault')
            ax_power.set_title('Power Dispatch Response')
            ax_power.set_xlabel('Step')
            ax_power.set_ylabel('Power (kW)')
            ax_power.legend(fontsize=7)
            ax_power.grid(True, alpha=0.3)

            ax_volt = axes[1, 1]
            if all_steps:
                voltages = [s.get("voltage_pu", 1.0) for s in all_steps]
                ax_volt.plot(step_nums, voltages, 'g-', linewidth=1.5)
                ax_volt.axhline(y=1.0, color='k', linestyle='--', alpha=0.3)
                ax_volt.axhline(y=0.95, color='r', linestyle=':', alpha=0.5)
                ax_volt.axhline(y=1.05, color='r', linestyle=':', alpha=0.5)
                ax_volt.fill_between(step_nums, 0.95, 1.05, alpha=0.1, color='green')
                fault_idx = len(pre_fault_steps)
                ax_volt.axvline(x=fault_idx, color='red', linestyle='--', alpha=0.7)
            ax_volt.set_title('Voltage (p.u.)')
            ax_volt.set_xlabel('Step')
            ax_volt.set_ylabel('Voltage (p.u.)')
            ax_volt.grid(True, alpha=0.3)

            ax_soc = axes[2, 0]
            if all_steps:
                socs = [s.get("soc", 0.5) * 100 for s in all_steps]
                ax_soc.plot(step_nums, socs, 'c-', linewidth=1.5)
                ax_soc.axhline(y=10, color='r', linestyle=':', alpha=0.5, label='Min SOC')
                ax_soc.axhline(y=90, color='r', linestyle=':', alpha=0.5, label='Max SOC')
                fault_idx = len(pre_fault_steps)
                ax_soc.axvline(x=fault_idx, color='red', linestyle='--', alpha=0.7)
            ax_soc.set_title('BESS State of Charge')
            ax_soc.set_xlabel('Step')
            ax_soc.set_ylabel('SOC (%)')
            ax_soc.legend(fontsize=8)
            ax_soc.grid(True, alpha=0.3)

            ax_summary = axes[2, 1]
            ax_summary.axis('off')
            summary_text = self._generate_summary_text(line_id, fault_result, all_steps)
            ax_summary.text(0.05, 0.95, summary_text, transform=ax_summary.transAxes,
                           fontsize=9, verticalalignment='top', fontfamily='monospace',
                           bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

            fig.tight_layout()
            fig.savefig(tmp_path, format='pdf', dpi=150, bbox_inches='tight')
            plt.close(fig)

            with open(tmp_path, 'rb') as f:
                pdf_bytes = f.read()
        finally:
            try:
                os.unlink(tmp_path)
            except:
                pass

        return pdf_bytes

    def _run_pre_fault(self, fault_env: FaultInjectionEnv, mappo: MAPPO,
                       n_steps: int) -> List[Dict[str, Any]]:
        steps = []
        obs, _ = fault_env.reset(seed=42)
        for _ in range(n_steps):
            actions, _, _ = mappo.select_actions(obs, deterministic=True)
            obs, rewards, terminated, truncated, info = fault_env.step(actions)
            steps.append(info)
            if terminated or truncated:
                break
        return steps

    def _run_post_fault(self, fault_env: FaultInjectionEnv, mappo: MAPPO,
                        n_steps: int) -> List[Dict[str, Any]]:
        steps = []
        obs = {k: fault_env._get_shared_observation() for k in FaultInjectionEnv.AGENT_NAMES}
        for _ in range(n_steps):
            actions, _, _ = mappo.select_actions(obs, deterministic=True)
            obs, rewards, terminated, truncated, info = fault_env.step(actions)
            steps.append(info)
            if terminated or truncated:
                break
        return steps

    def _generate_summary_text(self, line_id: str, fault_result: Dict[str, Any],
                                all_steps: List[Dict[str, Any]]) -> str:
        freq_nadir = fault_result.get("frequency_nadir", 50.0)
        freq_peak = fault_result.get("frequency_peak", 50.0)
        imbalance = fault_result.get("initial_imbalance_kw", 0.0)
        affected = fault_result.get("affected_agent", "unknown")
        is_stable = fault_result.get("frequency_nadir", 50.0) > 49.5

        lines = [
            "FAULT ANALYSIS SUMMARY",
            "=" * 40,
            f"Report Time:    {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"Fault Line:     {line_id}",
            f"Affected Agent: {affected}",
            f"Imbalance:      {imbalance:.1f} kW",
            "",
            "FREQUENCY RESPONSE",
            "-" * 40,
            f"Frequency Nadir: {freq_nadir:.3f} Hz",
            f"Frequency Peak:  {freq_peak:.3f} Hz",
            f"Max Deviation:   {abs(freq_nadir - 50.0):.3f} Hz",
            f"System Stable:   {'YES' if is_stable else 'NO'}",
            "",
            "ASSESSMENT",
            "-" * 40,
        ]
        if is_stable:
            lines.append("PASS: MARL policy maintained frequency")
            lines.append("      stability after N-1 contingency.")
        else:
            lines.append("FAIL: Frequency exceeded tolerance.")
            lines.append("      Policy adjustment required.")
        if all_steps:
            post = all_steps[len(all_steps) // 2:]
            if post:
                avg_v = np.mean([s.get("voltage_pu", 1.0) for s in post])
                lines.append(f"Post-fault Avg Voltage: {avg_v:.4f} p.u.")
        return "\n".join(lines)

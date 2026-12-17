"""Attribute the gap to strategic decisions with paired games and recorded terminal branches."""
import numpy as np
import torch

from averaged_mc_fit import ROOT, REF, records, saved, digest, read
from fresh_trim_train import first_cut, evaluate
from search_core import publish
from search_report import pair, stats
from token_rollout import Pool


class SplitPolicy(torch.nn.Module):
    def __init__(self, student, reference, use_reference):
        super().__init__()
        self.student = student
        self.reference = reference
        self.use_reference = use_reference

    def forward(self, state, rows, actions):
        student, value = self.student(state, rows, actions)
        teacher, _ = self.reference(state, rows, actions)
        board = state[:, 0, 6] > 0
        if self.use_reference == 'inventory':
            mask = ~board
        elif self.use_reference == 'board':
            mask = board
        else:
            mask = ~first_cut(state)
        return torch.where(mask[:, None], teacher, student), value


@torch.inference_mode()
def branch_comparison(student, teacher):
    data = records(32, 32, all_terminal=True)
    held = np.flatnonzero(data['seed'] % 13 == 0)
    metrics = {}
    for start in range(0, len(held), 128):
        indices = held[start:start + 128]
        s, x, a = [torch.as_tensor(data[key][indices], device='cuda') for key in ('state', 'x', 'ids')]
        choices = [net(s, x.float(), a)[0].argmax(1).tolist() for net in (student, teacher)]
        for i, sc, tc in zip(indices, *choices):
            group = ('first_slice' if data['first_slice'][i] else 'other_board'
                     if data['state'][i, 0, 6] else 'inventory')
            group_stats = metrics.setdefault(group, dict(roots=0, disagree=0, outside_table=0, gains=[]))
            group_stats['roots'] += 1
            if sc == tc:
                continue
            group_stats['disagree'] += 1
            student_col, teacher_col = [np.flatnonzero(data['options'][i] == k) for k in (sc, tc)]
            if not (student_col.size and teacher_col.size):
                group_stats['outside_table'] += 1
                continue
            diff = data['returns'][i, teacher_col[0]] - data['returns'][i, student_col[0]]
            group_stats['gains'].append(float(diff.mean()))
    for item in metrics.values():
        gains = np.array(item.pop('gains'))
        item.update(covered=len(gains), reference_wins=int((gains > 0).sum()), ties=int((gains == 0).sum()),
                    student_wins=int((gains < 0).sum()), reference_mean_gain=float(gains.mean()) if len(gains) else None)
    return metrics


def main():
    torch.set_num_threads(1)
    pool = Pool(128, 6, trim_decisions=True, preserve_parent=True)
    try:
        path = ROOT / 'best.pt'
        assert digest(path) == read(ROOT / 'selection.json')['sha256']
        student, teacher = saved(path), saved(REF)
        report = dict(student=digest(path), teacher=digest(REF), first_seed=75100000, count=1024,
                      branches=branch_comparison(student, teacher))
        print('Branches', report['branches'], flush=True)
        policies = dict(student=student, trajectory=teacher,
                        trajectory_on_inventory=SplitPolicy(student, teacher, 'inventory'),
                        trajectory_on_board=SplitPolicy(student, teacher, 'board'),
                        student_only_before_first_slice=SplitPolicy(student, teacher, 'common'))
        runs = {}
        for name, policy in policies.items():
            runs[name] = evaluate(policy, pool, report['first_seed'], report['count'])
            print(name, np.mean([r['score'] for r in runs[name]]), flush=True)
        report['strategies'] = {k: dict(scores=stats(v), vs_student=pair(v, runs['student']),
                                       vs_trajectory=pair(v, runs['trajectory'])) for k, v in runs.items()}
        report['per_seed'] = {k:[int(r['score']) for r in v] for k,v in runs.items()}
        publish(ROOT / 'trajectory-gap.json', report)
    finally:
        pool.close()


if __name__ == '__main__':
    main()

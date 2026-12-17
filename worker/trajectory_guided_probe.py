"""Estimate the value of a third legal proposal at the new student's disagreements."""
import json
import numpy as np
import torch

from averaged_mc_data import as_features
from fresh_trim_self import StudentInference
from planning_env import END_FRAME, PlanningEnv
from search_core import Position, atomic_npz, branch_matrix, digest, publish
from search_report import interval
from token_state import ObservationHistory
from trajectory_guided_eval import OUT, BENCHMARK


def sample_games(student, teacher, first, count, rng):
    # Take one uniformly sampled eligible disagreement per game, under the student.
    positions = []
    for seed in range(first, first + count):
        env = PlanningEnv(trim_decisions=True)
        env.reset(seed)
        positions.append(Position(env, ObservationHistory(True)))
    seen = np.zeros(count, dtype=int)
    picked = {}
    live = list(range(count))
    while live:
        group = [positions[i] for i in live]
        states, ids, logits, values = student.observe(group)
        reference = teacher.observe(group)[2]
        active = []
        for i, state, legal, z, value, t in zip(live, states, ids, logits, values, reference):
            pos = positions[i]
            preferred, other = int(z.argmax()), int(t.argmax())
            if pos.env.board < 0 and preferred != other and np.count_nonzero(legal >= 0) >= 3:
                seen[i] += 1
                if rng.integers(seen[i]) == 0:
                    alternative = next(int(c) for c in np.argsort(-z, kind='stable')
                                       if legal[c] >= 0 and c not in (preferred, other))
                    picked[i] = ((first+i, pos.fork(0), state, legal, z, value),
                                 [preferred, other, alternative])
            pos.env.step(int(legal[preferred]))
            if pos.env.frame < END_FRAME:
                active.append(i)
        live = active
    return [picked[i] for i in sorted(picked)]


def run(shard=None):
    torch.set_num_threads(1)
    checkpoint = OUT/'ordinary/best.pt'
    record = json.loads((OUT/'ordinary/result.json').read_text())
    assert digest(checkpoint) == record['selected_sha256']
    assert digest(BENCHMARK) == record['teacher']
    student, teacher = StudentInference(checkpoint), StudentInference(BENCHMARK)
    games = 128
    first = 75800000 if shard is None else 75900000 + games * shard
    output = (OUT/'ordinary/third-proposal.npz' if shard is None
              else OUT/f'preferences/part-{shard:02}.npz')
    if output.with_suffix('.json').exists():
        metadata = json.loads(output.with_suffix('.json').read_text())
        if (metadata['first'] != first or metadata['data_sha256'] != digest(output)
                or metadata['candidate'] != digest(checkpoint) or metadata['teacher'] != digest(BENCHMARK)):
            raise ValueError(output)
        return
    salt = 0 if shard is None else 1000 + shard
    entries = sample_games(student, teacher, first, games, np.random.default_rng(758 + salt))
    roots, options = zip(*entries)
    rng = np.random.default_rng(901835 + salt)
    batches = []
    for start in range(0, len(roots), 12):
        _, returns, _ = branch_matrix(student, roots[start:start+12], 3, 12, 800, rng,
                                      option_sets=options[start:start+12])
        batches.append(returns)
    scores = np.concatenate(batches)
    # Select using six future draws. The six remaining future draws independently
    # measure the return of that choice against both fixed policies' proposals.
    screen = scores[:, :, :6].mean(axis=2)
    confirm = scores[:, :, 6:].mean(axis=2)
    ix = np.arange(len(roots))
    best_pair = screen[:, :2].argmax(axis=1)
    best_three = screen.argmax(axis=1)
    gains = dict(search_vs_student=confirm[ix, best_three]-confirm[:, 0],
                 search_vs_teacher_proposal=confirm[ix, best_three]-confirm[:, 1],
                 third_option_increment=confirm[ix, best_three]-confirm[ix, best_pair])
    atomic_npz(output, seed=np.array([r[0] for r in roots]), frame=np.array([r[1].env.frame for r in roots]),
               state=np.stack([r[2] for r in roots]), ids=np.stack([r[3] for r in roots]),
               x=np.stack([as_features(r[1], r[3]) for r in roots]), options=options, returns=scores)
    result = dict(first=first, games=games, roots=len(roots), branches=scores.size,
                  draws_for_selection=6, draws_for_evaluation=6, continuation='student',
                  candidate=digest(checkpoint), teacher=digest(BENCHMARK), data_sha256=digest(output),
                  selected=np.bincount(best_three, minlength=3).tolist(),
                  paired={key:dict(mean=float(x.mean()), ci=interval(x)) for key,x in gains.items()})
    publish(output.with_suffix('.json'), result)
    print(result, flush=True)


if __name__ == '__main__':
    import argparse
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing
    parser = argparse.ArgumentParser()
    parser.add_argument('--training-shards', type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.training_shards <= 16:
        parser.error('Choose 0 to run the pilot or 1 to 16 training shards')
    if args.training_shards:
        with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context('spawn')) as pool:
            list(pool.map(run, range(args.training_shards)))
    else:
        run()

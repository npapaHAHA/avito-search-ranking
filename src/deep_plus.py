import gc
import sys
import time

import numpy as np
import torch
from fit import W, load
from neural_ru import DEV, batches, fit_net, infer, transform
from plus_models import EXTRA, prev
from safetensors.torch import load_file, save_file

COLS = """pctr price age cat known uv ui uc ih cs ch up pr n f_item f_s dup_title dup_price p_rank pmean median before ichange gratio
pldiff aldiff pdiff prel ptrel pz pcv apct rpct cat_frac ui_frac ihgap uisum urank umin prmed psd asd plabs umin_gap u_better
pzprice pzage from_new from_exp avg_rep ucfrac corr_cost corr_age cost_rank new_rank repdiff p_norm p_fresh p_resid
qlen qwords tlen twords word_jac tlen_diff sim_diff set_sim_diff stemmed_diff overlap_diff pct_match_rank stemmed_rank tlen_mean pstem_rank
otherq prevh nexth viewdiff spricediff cpdiff n_pctr nsurprise nstd nabs nrank nover njump viewmatch additional altmatch
ru_cos ru_tok ru_nbprice ru_nbctr ru_seen ru_focus ru_cos_rank ru_tok_rank ru_cos_delta ru_tok_delta ru_center_delta ru_alt_delta ru_specific ru_trank
sx_cross sx_dt sx_dlog sx_plog sx_maxfuture sx_maxpast sx_shifts sx_overlap sx_p_rank sx_abs_rank sx_robust sx_previous sx_probjump sx_contribution sx_weighted sx_frommax sx_nexttime sx_lasttime sx_page sx_revpage sx_price_delta sx_latest_dist sx_view_dist sx_bigshift sx_viewcount sx_viewrank sx_user_rank sx_user_ratio sx_hist_rank sx_hist_ratio
wp_cov wp_bm wp_fuzzy wp_head wp_rare wp_nmiss wp_nde dist_num wp_first wp_extra wp_rare_extra wp_new wp_bad wp_shop wp_upper wp_prev wp_next wp_alt wp_hist wp_histprice wp_ctr wp_cost wp_peer wp_center wp_pp wp_bm_d wp_fuzzy_d wp_ctr_d wp_extra_d wp_bm_r wp_fuzzy_r wp_ctr_r wp_palt
xp_costlow xp_costhigh xp_agehigh xp_pgap xp_psecond xp_rankcost xp_comp xp_frontier xp_rankage xp_localp xp_localprice xp_matchp xp_condres xp_resblur xp_similarprice xp_similarlow xp_itemcluster xp_profile xp_base xp_rank xp_hi xp_ratio xp_fresh xp_relgap""".split()
SEEDS = [151, 887, 393]


def matrix(days):
    return load(days, EXTRA + ["xplus"], COLS)


def run(cut):
    saved = cut == 0
    start = time.time()
    if not saved:
        X, m, F = matrix(range(cut))
        print("Learning neural", cut, X.shape, flush=True)
        data, knots = transform(X)
        batch = batches(m)
        y = torch.as_tensor(m.weight, dtype=torch.float, device=DEV)
        del X, m
        gc.collect()
    else:
        knots = load_file(str(W / "pxknots.safetensors"))["table"].to(DEV)
    from neural_ru import QueryNet

    states = []
    if not saved:

        def checkpoint(net, epoch):
            if epoch in [4, 6, 8]:
                states.append({k: v.detach().clone() for k, v in net.state_dict().items()})

        for i, seed in enumerate(SEEDS):
            model = fit_net(data, y, batch, seed, 8, checkpoint)
            print("Done", seed, round(time.time() - start, 1), flush=True)
        del data, y, batch, model
        if cut == 5:
            save_file({"table": knots}, str(W / "pxknots.safetensors"))
            for i, state in enumerate(states):
                save_file(state, str(W / f"pxnet{i}.safetensors"))
    else:
        states = [load_file(str(W / f"pxnet{i}.safetensors")) for i in range(len(SEEDS) * 3)]
    for day in [cut] if 0 < cut < 5 else range(8, 13):
        T, v, tf = matrix([day])
        test, _ = transform(T, knots)
        bt = batches(v)
        del T
        net = QueryNet(test.shape[1]).to(DEV)
        scores = []
        for state in states:
            net.load_state_dict(state)
            scores.append(infer(net, test, bt))
        pred = np.mean(scores, axis=0)
        np.savez(W / f"extra_nn{day}.npz", idx=v.idx, p=pred)
        if day < 5:
            a = prev(day)
            l = np.load(W / f"extra_lgb{day}.npz")["p"]
            c = np.load(W / f"extra_cat{day}.npz")["p"]
            b = 0.35 * a + 0.4 * l + 0.25 * c
            print(
                day,
                "old, neural, trees blend, +25%, +40%",
                *[
                    round(v.score(z).mean(), 6)
                    for z in [a, pred, b, 0.75 * b + 0.25 * pred, 0.6 * b + 0.4 * pred]
                ],
                flush=True,
            )
        del test, bt


if __name__ == "__main__":
    for s in sys.argv[1:]:
        run(int(s))
        gc.collect()

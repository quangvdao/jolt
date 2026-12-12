use akita_config::{CommitmentConfig, TrustedScheduleCatalog};
use akita_params::zk::{AdmittedZkSchedule, ResidualGeometry, MIN_RESIDUAL_SIGMA_BINDING_RANK};
use akita_types::{sample_akita_setup_seed, AkitaExpandedSetup};
use akita_zk::{
    AkitaZkProfile, AkitaZkScheduleManifest, FirstMessageCommitSetup, PadCommitmentParams,
    Q128Profile, ResidualCommitmentSetup, SigmaWitnessLayout, ZkTailManifestEntry,
    PAD_DIGITS_PER_FIELD_ELEMENT,
};
use jolt_akita::{configs::JoltOneHotK16, AkitaField, AkitaScheduleArtifacts};
use jolt_akita_verifier::zk::{
    config::{Zk, CHUNKING},
    setup::completion_key,
    tail::TailPlan,
    zk_schedule_artifacts::{policy_binding, MANIFEST_FILE, PREFIXES_FILE},
    AkitaZkScheduleArtifacts,
};
use jolt_field::CanonicalEncoding;
use jolt_zk::masking::{PadIndex, PadLayout};
use rayon::prelude::*;
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    error::Error,
    fs,
    io::{self, Write},
    sync::Arc,
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn main() -> Result<()> {
    if std::env::args().skip(1).ne(["--json"]) {
        return Err("usage: zk_matrix_report --json".into());
    }
    let dir = AkitaScheduleArtifacts::packaged_directory();
    let catalog = TrustedScheduleCatalog::<Zk<JoltOneHotK16>>::from_artifact_bytes(
        &fs::read(dir.join("jolt-fp128-zk-onehot-k16.aks"))?,
        CHUNKING,
    )?;
    let config = catalog
        .rows()
        .filter_map(|r| r.schedule().zk)
        .max_by_key(|s| s.cut_level())
        .ok_or("no ZK config")?
        .config();
    let bundle = AkitaZkScheduleArtifacts::from_directory(&dir, config)?;
    let manifest = AkitaZkScheduleManifest::from_artifact_bytes::<Q128Profile>(
        &fs::read(dir.join(MANIFEST_FILE))?,
        &sample_akita_setup_seed(),
        policy_binding(&fs::read(dir.join(PREFIXES_FILE))?),
        config,
    )?;
    let mut cases = Vec::new();
    for log_t in [20, 22, 24] {
        cases.push(report(&bundle.k16, 16, log_t, &manifest, &bundle)?);
    }
    cases.push(report(&bundle.k256, 256, 24, &manifest, &bundle)?);
    let mut out = io::stdout().lock();
    serde_json::to_writer_pretty(&mut out, &cases)?;
    writeln!(out)?;
    Ok(())
}

fn report<C: CommitmentConfig>(
    catalog: &TrustedScheduleCatalog<C>,
    k: usize,
    log_t: usize,
    manifest: &AkitaZkScheduleManifest,
    bundle: &AkitaZkScheduleArtifacts,
) -> Result<Value> {
    let mut rows = catalog
        .rows()
        .filter(|r| r.profiles().final_group.group.num_vars() == log_t + k.ilog2() as usize);
    let row = rows.next().ok_or("missing opening")?;
    assert!(rows.next().is_none());
    let mut tails = manifest
        .tails
        .iter()
        .filter(|e| e.opening_row_digest == row.selection().row_digest);
    let entry = tails.next().ok_or("missing tail")?;
    assert!(tails.next().is_none());
    let schedule = row.schedule();
    let admitted =
        AdmittedZkSchedule::new(schedule, C::committed_source_contract()?, C::EXT_DEGREE)?;
    let geometry = ResidualGeometry::new(admitted, AkitaField::MODULUS_BITS)?;
    let len = schedule
        .recursive_folds
        .get(geometry.config.cut_level() as usize - 1)
        .ok_or("missing cut")?
        .output_witness_len;
    let expanded = Arc::new(AkitaExpandedSetup::derive_stream(
        sample_akita_setup_seed(),
        entry.required_stream_len,
    )?);
    let residual = ResidualCommitmentSetup::<AkitaField>::new(geometry, expanded, len)?;
    let plan = tail(&residual, entry)?;
    let pad = plan.pad_setup.params();
    let first = First::from_expanded(
        Arc::clone(residual.expanded()),
        SigmaWitnessLayout::required_v_len(Some(residual.geometry()), &pad)?,
    )?;
    let w = SigmaWitnessLayout::compute(Some(&residual), &plan.pad_setup, &first)?;
    assert_eq!(entry.nu_z, plan.sigma.projection_plan.nu_z() as usize);
    assert_eq!(entry.nu_aux, w.nu_aux);
    assert_eq!(entry.required_stream_len, plan.entry.required_stream_len);
    let key = completion_key(&bundle.z, entry.nu_z, entry.nu_aux)?;
    let groups = bundle.aux.resolve_key(&key)?.profiles();
    let [z] = groups.precommitteds.as_slice() else {
        return Err("expected one response group".into());
    };
    let aux = &groups.final_group;
    let root = &z.inner.matrix;
    assert_eq!(root.input_width(), aux.inner.matrix.input_width());
    assert_eq!(root.output_rank(), aux.inner.matrix.output_rank());
    assert_eq!(root.ring_dimension(), aux.inner.matrix.ring_dimension());
    let d = residual.ring_dim();
    let blocks = residual.live_blocks();
    let slices = Q128Profile::FIRST_MSG_SLICES;
    let mut matrices = vec![
        matrix(
            "A_res",
            "residual inner",
            (residual.inner_rank(), residual.block_width(), d),
            "residual blocks",
            blocks,
            blocks,
        ),
        matrix(
            "[B_res|B'_res]",
            "residual outer",
            (
                residual.outer_rank(),
                (w.t_hat_res_len + w.r_res_len) / d,
                d,
            ),
            "none",
            1,
            1,
        ),
        matrix(
            "A_p",
            "pad commitment",
            (pad.rank_p, pad.total_cols, pad.ring_dim),
            "none",
            1,
            1,
        ),
        matrix(
            "L",
            "masking row",
            (
                pad.claim_extension_degree(),
                pad.blinding_cols,
                pad.ring_dim,
            ),
            "none",
            1,
            1,
        ),
        matrix(
            "A_fm",
            "first message",
            (
                Q128Profile::FIRST_MSG_RANK,
                first.slice_cols(),
                Q128Profile::FIRST_MSG_RING_DIM,
            ),
            "first-message slices",
            0,
            slices,
        ),
    ];
    for (chain, compressor, attempt) in [
        ("res", residual.u_res_compression(), false),
        ("p", plan.pad_setup.compression(), false),
        ("fm", first.compression(), true),
    ] {
        for (name, cols, dim) in [
            ("K1", compressor.map1().input_width(), w.compression_d1),
            ("K2", compressor.map2().input_width(), w.compression_d2),
        ] {
            matrices.push(matrix(
                &format!("{name}_{chain}"),
                "binary compression",
                (1, cols, dim),
                "common prefix across chains",
                usize::from(!attempt),
                usize::from(attempt),
            ));
        }
    }
    matrices.push(matrix(
        "A_0",
        "completion root",
        (
            root.output_rank(),
            root.input_width(),
            root.ring_dimension(),
        ),
        "response and auxiliary blocks",
        z.blocks.live_blocks + aux.blocks.live_blocks,
        0,
    ));
    let config = residual.geometry().config;
    let response = BTreeMap::from([
        ("w_k_padded", w.w_k_padded_len),
        ("t_hat_res", w.t_hat_res_len),
        ("r_res", w.r_res_len),
        ("pad", w.pad_len),
    ]);
    let auxiliary = BTreeMap::from([
        ("bin_a", w.bin_first_msg_len),
        ("bin_theta", w.bin_theta_len),
        ("xi_res", w.xi_a1_len + w.xi_a2_len),
        ("xi_p", w.xi_p1_len + w.xi_p2_len),
        ("xi_fm", w.xi_fm1_len + w.xi_fm2_len),
    ]);
    Ok(json!({
        "k": k, "log_t": log_t, "trace_length": 1usize << log_t,
        "cut_level": config.cut_level(), "response_digits": config.response_digits(),
        "rej1_alpha": config.rej1_alpha(), "d_res": d, "first_msg_slices": slices,
        "required_stream_len": entry.required_stream_len, "pad_parameters": pad,
        "matrices": matrices,
        "group_0": group(response,w.n_z,entry.nu_z,z.blocks.live_blocks),
        "group_1": group(auxiliary,w.n_aux,entry.nu_aux,aux.blocks.live_blocks),
        "compression_entries_by_level": {
            "xi_res": [w.xi_a1_len,w.xi_a2_len],
            "xi_p": [w.xi_p1_len,w.xi_p2_len],
            "xi_fm": [w.xi_fm1_len,w.xi_fm2_len]
        }
    }))
}

type First = FirstMessageCommitSetup<
    AkitaField,
    { Q128Profile::FIRST_MSG_RING_DIM },
    { Q128Profile::COMPRESSION_D1 },
    { Q128Profile::COMPRESSION_D2 },
    { Q128Profile::CRT_NUM_PRIMES },
    { Q128Profile::FIRST_MSG_SLICES },
>;

fn group(parts: BTreeMap<&str, usize>, active: usize, log_size: usize, blocks: usize) -> Value {
    assert_eq!(parts.values().sum::<usize>(), active);
    assert!(active <= 1usize << log_size);
    json!({
        "components": parts, "active": active,
        "padded_log_size": log_size, "root_blocks": blocks
    })
}

fn matrix(
    name: &str,
    role: &str,
    (rows, cols, ring_dim): (usize, usize, usize),
    shared: &str,
    fixed: usize,
    per_attempt: usize,
) -> Value {
    let field_bytes = AkitaField::MODULUS_BITS.div_ceil(8) as usize;
    let bytes = rows * cols * ring_dim * field_bytes;
    json!({
        "name": name, "role": role, "rows": rows, "cols": cols,
        "ring_dimension": ring_dim, "field_bytes": field_bytes,
        "bytes": bytes, "mib": bytes as f64 / 1_048_576.0,
        "shared_across": shared, "applications_per_proof": fixed + per_attempt,
        "additional_per_retry": per_attempt
    })
}

fn tail(
    residual: &ResidualCommitmentSetup<AkitaField>,
    entry: &ZkTailManifestEntry,
) -> Result<TailPlan> {
    let d = residual.ring_dim();
    let rank = MIN_RESIDUAL_SIGMA_BINDING_RANK;
    // AKZKMD02 binds counts in the tail digest, but only stores a separate hash
    // of pad order. Any distinct operand indices suffice for geometry.
    let empty = PadLayout::new(0, 0)?;
    let minimum = PadCommitmentParams::new(Q128Profile::MODULUS_PROFILE, d, rank, &empty)?;
    let max_cols = entry.required_stream_len / d / (rank + minimum.claim_extension_degree());
    let capacity = max_cols
        .checked_sub(minimum.total_cols)
        .ok_or("short pad stream")?;
    let slots = d / PAD_DIGITS_PER_FIELD_ELEMENT;
    // Try a full-width pad matrix first. Another shared view can set the maximum.
    (0..capacity + 1)
        .into_par_iter()
        .by_exponential_blocks()
        .find_map_any(|unused| {
            let available = capacity - unused;
            let mut layout = empty.clone();
            for operands in 0..=available / minimum.g_mask_cols {
                let regular_cols = available - operands * minimum.g_mask_cols;
                layout.operand_pads = (0..operands).map(PadIndex).collect();
                let end = regular_cols * slots;
                for regular in (end + 1).saturating_sub(slots)..=end {
                    layout.num_pads = regular + operands;
                    layout.auxiliary = layout.num_pads..layout.num_pads;
                    if let Ok(plan) = TailPlan::new(residual, &layout, entry.opening_row_digest) {
                        if plan.entry.tail_digest == entry.tail_digest {
                            return Some(plan);
                        }
                    }
                }
            }
            None
        })
        .ok_or_else(|| "no pad counts reproduce the packaged tail digest".into())
}

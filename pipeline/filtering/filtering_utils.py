import os
import numpy as np
import healpy as hp
import matplotlib.pyplot as plt

from pixell import enmap, enplot
from sotodlib.coords.demod import make_map
from sotodlib.coords.helpers import get_deflected_sightline
from sotodlib.coords import P


def get_atomics_maps_list(
    sim_id,
    sim_type,
    atomic_metadata,
    freq_label,
    atomic_sim_dir,
    split_label,
    sim_string_format,
    mfmt=".fits",
    pix_type="car",
    logger=None,
    ignore_if_nan=True,
    file_stats_only=False,
):
    """
    Returns a list of filtered atomic maps that correpsond to a given
    simulation ID, given a list of atomic metadata.

    Parameters:
        sim_id: int
            Simulation ID.
        sim_type: str
            Type of simulation as defined in the filtering yaml file.
        atomic_metadata: list
            List of tuples of strings (obs_id, wafer).
        freq_label: str
            Frequency label as defined in the filtering yaml file.
        atomic_sim_dir: str
            Directory of atomic sims.
        split_label: str
            Map string label corresponding to the split, e.g. 'det_left'
        sim_string_format: str
            String format for the filtered atomic maps.
            Must contain {sim_id}, {sim_type}.
        mfmt: str
            Atomic file name ending.
        pix_type: str
            Pixelization type; either 'car' or 'hp'.
        logger: sotodlib.preprocess.preprocess_util.logger
            Logger instance to print output.
        ignore_if_nan: bool
            Whether to skip the atomics that contain at least one NAN value.
        file_stats_only: bool
            If True, only output natomics_total, natomics_existing
    Returns:
        wmap_list: list
            List of weighted maps (numpy.ndmap or numpy.ndarray)
        w_list: list
            List of map weights (numpy.ndmap or numpy.ndarray)
    """
    wmap_list, w_list = ([], [])

    num_real = 0
    for id, (obs_id, wafer) in enumerate(atomic_metadata):
        if sim_id is None:
            atomic_fname = sim_string_format.format(sim_id="NULL", sim_type=sim_type, freq_channel=freq_label)
        else:
            atomic_fname = sim_string_format.format(sim_id=sim_id, sim_type=sim_type, freq_channel=freq_label)
        atomic_fname = atomic_fname.replace(mfmt, f"_{obs_id}_{wafer}_{split_label}{mfmt}").split("/")[-1]
        fname_wmap, fname_w = (
            f"{atomic_sim_dir}/{atomic_fname.replace(mfmt, f'_{s}{mfmt}')}" for s in ("wmap", "weights")
        )

        # Observations can vanish if the FP thinning and the detector cuts
        # conspire such that no detectors are left. Since this is a rare
        # case, it is acceptable to just ignore those when coadding.
        if not (os.path.isfile(fname_wmap) and os.path.isfile(fname_w)):
            continue
        else:
            num_real += 1

        if not file_stats_only:
            if pix_type == "car":
                try:
                    wmap = enmap.read_map(fname_wmap)
                    w = enmap.read_map(fname_w)
                except Exception as e:
                    print(f"Failed to read map files: {e}")
                    raise
            elif pix_type == "hp":
                wmap = hp.read_map(fname_wmap, field=range(3), nest=True)
                w = hp.read_map(fname_w, field=range(3), nest=True)

            if np.isnan(wmap).any() or np.isnan(w).any():
                logger.debug(f"Atomic has NANs. Skipping {fname_wmap}")
            else:
                wmap_list.append(wmap)
                w_list.append(w)
    num_ideal = id + 1
    if not file_stats_only:
        num_real = len(wmap_list)
    completeness = float(num_real / num_ideal)
    logging = logger.info
    if not file_stats_only:
        if completeness < 0.98:
            logging = logger.warning
        if completeness < 0.90:
            logging = logger.error
        logging(f"{num_ideal} atomics expected, {num_real} atomics at disk.")

    if file_stats_only:
        return num_ideal, num_real
    return wmap_list, w_list


def save_and_plot_map(map, out_fname, out_dir, plot_dir, pix_type="car", do_plot=True):
    """
    Saves and optionally plots TQU map.
    """
    if pix_type == "car":
        enmap.write_map(f"{out_dir}/{out_fname}", map)

    elif pix_type == "hp":
        hp.write_map(f"{out_dir}/{out_fname}", map, dtype=np.float64, overwrite=True, nest=True)
    if not do_plot:
        return

    for i, f in zip([0, 1, 2], ["I", "Q", "U"]):
        if pix_type == "car":
            if isinstance(map, tuple):
                map = map[0]  # For enmap.ndmaps
            plot = enplot.plot(map[i], color="planck", ticks=10, range=1.7, colorbar=True)
            enplot.write(f"{plot_dir}/{out_fname.replace('.fits', '')}_{f}", plot)

        elif pix_type == "hp":
            plt.figure()
            hp.mollview(map[i], cmap="RdYlBu_r", min=-1.7, max=1.7, cbar=True, nest=True, unit=r"$\mu$K")
            plt.savefig(f"{plot_dir}/{out_fname.replace('.fits', '')}_{f}.png")
            plt.close()


def get_query_atomics(freq_channel, ctimes, split_label="science", query_restrict="median_weight_qu < 2e10"):
    """ """
    ctimes = list(map(int, ctimes))
    ctimes_write = tuple(np.asarray(ctimes).tolist())
    if len(ctimes) == 1:
        ctimes_write = f"({ctimes[0]})"
    query = f"""
            SELECT obs_id, wafer
            FROM atomic
            WHERE freq_channel == '{freq_channel}'
            AND ctime IN {ctimes_write}
            AND split_label == '{split_label}'
            """
    if split_label != "science":
        # The "valid" argument is not meant to be used with the "science" split
        query += " AND valid == 1"
    elif query_restrict:
        # If we want "science", then we have to use "query_restrict". On the
        # other hand, if we don't use the "science" split, the observations
        # will have been restricted prior to that, so we ignore it there.
        query += f" AND {query_restrict}"
    return query


def get_fullsky_geometry(res_arcmin=5.0, variant="fejer1"):
    """
    Generates a fullsky CAR template at resolution res-arcmin.
    """
    res = res_arcmin * np.pi / 180 / 60
    return enmap.fullsky_geometry(res=res, proj='car', variant=variant)


def make_map_wrapper(
    obs, split_labels, pix_type="hp", shape=None, wcs=None, nside=None, site=None, logger=None, apply_wobble=False
):
    """ """
    obs.wrap("weather", np.full(1, "toco"))
    obs.wrap("site", np.full(1, site))
    if pix_type == "car":
        nside = None
        assert wcs is not None
    elif pix_type == "hp":
        wcs = None
        assert nside is not None

    if hasattr(obs.preprocess, "noiseQ_mapmaking"):  # ISO v2 and v3
        if hasattr(obs.preprocess.noiseQ_mapmaking, "std"):
            inv_var = 1 / obs.preprocess.noiseQ_mapmaking.std**2
        elif hasattr(obs.preprocess.noiseQ_mapmaking, "white_noise"):
            inv_var = 1 / obs.preprocess.noiseQ_mapmaking.white_noise**2
        else:
            raise ValueError("obs.preprocess.noiseQ_mapmaking does not have either a std or white_noise")
    elif hasattr(obs.preprocess, "noiseQ_nofit"):  # ISO v1
        inv_var = 1 / obs.preprocess.noiseQ_nofit.white_noise**2
    else:
        logger.error("No white noise fits available in the metadata.")

    wmap_dict = {}
    weights_dict = {}

    for split_label in split_labels:
        cuts = obs.flags.glitch_flags + ~obs.preprocess.split_flags.cuts[split_label]  # noqa

        if apply_wobble and ("wobble_params" in obs):
            sight = get_deflected_sightline(obs)
        else:
            sight = None
        Proj = P.for_tod(obs, sight=sight, wcs_kernel=wcs, comps='TQU', cuts=cuts, hwp=True, interpol=None)
        result = make_map(obs, P=Proj, det_weights=2 * inv_var, det_weights_demod=inv_var)
        wmap_dict[split_label] = result['weighted_map']
        weights_dict[split_label] = result['weight']
        # transform (3, 3, N, n) array to (3, N, n) keeping only diagonals
        # in the first two dimensions. Copy, since a view would keep the full
        # (3, 3, N, n) array in memory.
        weights_dict[split_label] = np.moveaxis(weights_dict[split_label].diagonal(), -1, 0).copy()

    return wmap_dict, weights_dict


def check_none(item, label, logger=None, rank=0):
    if item is None:
        out = [None]
        if rank == 0 and logger is not None:
            logger.warning(f"No {label} considered. If this is by mistake, please ensure to add in the config.")
    else:
        out = item
    return out


def process_sim_ids(sim_ids):
    if isinstance(sim_ids, str):
        if "," in sim_ids:
            id_min, id_max = sim_ids.split(",")
            sim_ids = np.arange(int(id_min), int(id_max) + 1)
        else:
            sim_ids = np.array([int(sim_ids)])
    elif not isinstance(sim_ids, list):
        raise ValueError("Argument 'sim_ids' has the wrong format")
    return sim_ids


def process_sim_args(args, rank, logger):
    sim_types = check_none(args.filtering.sim_types, 'sim_types', logger, rank)
    sim_ids = check_none(args.filtering.sim_ids, 'sim_ids', logger, rank)
    sim_ids = process_sim_ids(sim_ids)
    if rank == 0:
        logger.debug(f"Processing sim_ids {sim_ids} in parallel.")
    sim_dir = args.filtering.sim_dir
    sim_string_format = args.filtering.sim_string_format

    return sim_types, sim_ids, sim_dir, sim_string_format


def get_pix_type_args(args):
    # Pixelization arguments
    pix_type = args.pix_type
    if pix_type == "hp":
        nside = args.filtering.nside
        mfmt = ".fits"  # TODO: test fits.gz for HEALPix
        car_map_template = None
    elif pix_type == "car":
        nside = None
        mfmt = ".fits"
        car_map_template = args.car_map_template
        if car_map_template is not None:
            _, wcs = enmap.read_map_geometry(car_map_template)
        else:
            _, wcs = get_fullsky_geometry()  # Could be problematic if using all default values! # noq
    return pix_type, mfmt, car_map_template, nside, wcs


def load_shared_sim_maps(comm, map_files, car_map_template=None, dec_margin_deg=5.0, logger=None):
    """
    Loads a set of CAR input simulation maps once per compute node into MPI
    shared memory, so that all ranks on a node use the same copy instead of
    each rank reading every map from disk for every atomic.

    The ranks of a node split the reading between them (rank i of the node
    reads maps i, i + node_size, ...). If car_map_template is given, only
    the declination band covered by the template, plus dec_margin_deg on
    each side, is kept. The full RA range is always kept, so the maps stay
    pixel-aligned with the input files.

    This is collective over comm: every rank must call it, with the same
    map_files. Free the returned window collectively with win.Free() once
    the maps are no longer needed.

    Parameters
    ----------
        comm: MPI.Comm
            Communicator over all ranks.
        map_files: list of str
            Paths of the input maps. Duplicates are ignored. All maps must
            share the same geometry.
        car_map_template: str
            Optional path to the CAR geometry of the output maps, used to
            restrict the declination range held in memory.
        dec_margin_deg: float
            Margin in degrees added to each side of the template's
            declination range. Pointing outside the kept band would
            silently project zeros, so keep this generous.
        logger: logging.Logger
            Optional logger.
    Returns
    -------
        maps: dict
            {map_file: enmap.ndmap}, views into the node-shared buffer.
            They must be treated as read-only.
        win: MPI.Win
            The shared-memory window holding the maps.
    """
    from mpi4py import MPI

    map_files = sorted(set(map_files))
    nmaps = len(map_files)
    rank = comm.Get_rank()
    node_comm = comm.Split_type(MPI.COMM_TYPE_SHARED)
    node_rank = node_comm.Get_rank()
    node_size = node_comm.Get_size()

    # Geometry of the input maps and of the declination band to keep
    if rank == 0:
        shape_full, wcs_full = enmap.read_map_geometry(map_files[0])
        ny, nx = shape_full[-2:]
        y0, y1 = 0, ny
        if car_map_template is not None:
            shape_t, wcs_t = enmap.read_map_geometry(car_map_template)
            box = enmap.box(shape_t, wcs_t)  # [[dec0, ra0], [dec1, ra1]] in rad
            margin = np.deg2rad(dec_margin_deg)
            decs = [np.min(box[:, 0]) - margin, np.max(box[:, 0]) + margin]
            ys = enmap.sky2pix(shape_full, wcs_full, [decs, [0.0, 0.0]])[0]
            y0 = max(0, int(np.floor(np.min(ys))))
            y1 = min(ny, int(np.ceil(np.max(ys))) + 1)
        geom = (tuple(shape_full), wcs_full, y0, y1)
    else:
        geom = None
    shape_full, wcs_full, y0, y1 = comm.bcast(geom, root=0)

    # WCS of rows y0:y1 (same as slicing an ndmap)
    wcs_cut = wcs_full.deepcopy()
    wcs_cut.wcs.crpix[1] -= y0
    shape_cut = tuple(shape_full[:-2]) + (y1 - y0, shape_full[-1])

    dtype = np.dtype(np.float64)  # so3g projects from float64 maps
    nbytes = nmaps * int(np.prod(shape_cut)) * dtype.itemsize
    if rank == 0 and logger is not None:
        logger.info(
            f"Loading {nmaps} sim maps into node-shared memory: rows {y0}:{y1} "
            f"of {shape_full[-2]}, {nbytes / 1024**3:.1f} GiB per node."
        )

    win = MPI.Win.Allocate_shared(nbytes if node_rank == 0 else 0, dtype.itemsize, comm=node_comm)
    buf, _ = win.Shared_query(0)
    arr = np.ndarray(buffer=buf, dtype=dtype, shape=(nmaps,) + shape_cut)

    win.Fence()
    for imap in range(node_rank, nmaps, node_size):
        m = enmap.read_map(map_files[imap])
        if tuple(m.shape) != tuple(shape_full):
            raise ValueError(f"{map_files[imap]} has shape {m.shape}, expected {shape_full}.")
        m = m[..., y0:y1, :]
        if not (np.allclose(m.wcs.wcs.crpix, wcs_cut.wcs.crpix)
                and np.allclose(m.wcs.wcs.cdelt, wcs_cut.wcs.cdelt)
                and np.allclose(m.wcs.wcs.crval, wcs_cut.wcs.crval)):
            raise ValueError(f"{map_files[imap]} does not share the geometry of {map_files[0]}.")
        arr[imap] = m
        del m
    win.Fence()

    maps = {fname: enmap.ndmap(arr[imap], wcs_cut) for imap, fname in enumerate(map_files)}
    return maps, win

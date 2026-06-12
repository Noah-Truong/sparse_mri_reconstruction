
import h5py
import numpy as np

src = "data/e95394c3-e140-4d82-b7b6-aa2eaea24b09.h5"
dest = "kspace_extracted.h5"

ACQ_IS_PARALLEL_CALIBRATION = np.uint64(1) << np.uint64(19)

with h5py.File(src, "r") as f:
    data = f["dataset/data"]
    head = data["head"]
    flags = head["flags"][:]
    nsamp = head["number_of_samples"][:]
    idx = head["idx"]
    e1 = idx["kspace_encode_step_1"][:]   
    e2 = idx["kspace_encode_step_2"][:]   
    ncoil = int(head["active_channels"][0])

    is_calib = (flags & ACQ_IS_PARALLEL_CALIBRATION) != 0
    is_img = ~is_calib

    KX = int(nsamp[is_img].max())    
    KY = 240
    KZ = 208                              
    CAL_KX = int(nsamp[is_calib].max())    
    CAL_NY = int(e1[is_calib].max()) + 1   
    CAL_NZ = int(e2[is_calib].max()) + 1   

    img_pos = np.where(is_img)[0]
    cal_pos = np.where(is_calib)[0]
    print(f"coils={ncoil}  imaging lines={img_pos.size}  calib lines={cal_pos.size}")
    print(f"imaging grid [coil,kz,ky,kx] = [{ncoil},{KZ},{KY},{KX}]")
    print(f"calib grid   [coil,kz,ky,kx] = [{ncoil},{CAL_NZ},{CAL_NY},{CAL_KX}]")

    raw = data["data"] 

    def line_complex(i, ns):
        v = raw[i].reshape(ncoil, ns, 2)
        return v[..., 0] + 1j * v[..., 1]

    with h5py.File(dest, "w") as o:
        ks = o.create_dataset(
            "kspace", shape=(ncoil, KZ, KY, KX), dtype=np.complex64,
            chunks=(ncoil, 1, KY, KX), compression="gzip", compression_opts=4,
        )
        mask = np.zeros((KZ, KY), dtype=np.uint8)
        order = np.argsort(e2[img_pos], kind="stable")
        img_sorted = img_pos[order]
        ez_sorted = e2[img_sorted]
        boundaries = np.searchsorted(ez_sorted, np.arange(KZ + 1))

        written = 0
        for kz in range(KZ):
            sl, sr = boundaries[kz], boundaries[kz + 1]
            if sr == sl:
                continue
            slab = np.zeros((ncoil, KY, KX), dtype=np.complex64)
            for i in img_sorted[sl:sr]:
                ky = int(e1[i])
                slab[:, ky, :] = line_complex(i, KX)
                mask[kz, ky] = 1
            ks[:, kz, :, :] = slab
            written += sr - sl
            if kz % 16 == 0:
                print(f"  kz {kz}/{KZ}  ({written}/{img_pos.size} lines)")

        o.create_dataset("mask", data=mask, compression="gzip")
        o.create_dataset("encode_e1", data=e1[is_img].astype(np.uint16))
        o.create_dataset("encode_e2", data=e2[is_img].astype(np.uint16))

        cal = np.zeros((ncoil, CAL_NZ, CAL_NY, CAL_KX), dtype=np.complex64)
        for i in cal_pos:
            cal[:, int(e2[i]), int(e1[i]), :] = line_complex(i, CAL_KX)
        o.create_dataset("calibration", data=cal, compression="gzip", compression_opts=4)

        o.attrs["encoded_matrix"] = [KX, KY, KZ]
        o.attrs["axis_order"] = np.bytes_("kspace dims = [coil, kz(e2), ky(e1), kx(readout)]")
        o.attrs["readout_oversampling"] = 2 
        o.attrs["n_imaging_lines"] = int(img_pos.size)

print(f"\nDone -> {dest}")

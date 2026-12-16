import pickle
import os
import numpy as np
import pandas as pd
from nibabel import aff2axcodes
from sklearn.decomposition import PCA
import nibabel as nib
from typing import Tuple, List, Dict, Union
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import DBSCAN
from pathlib import Path
PathLike = Union[str, Path]

# Directory with precomputed baseline data (relative to this file)
DATA_DIR = Path(__file__).resolve().parent / "data"
ALIGNED_SURFACES_DIR = DATA_DIR / "aligned_surfaces"


def set_nifti_orientation(image: np.ndarray, voxel_size: np.ndarray, affine: Tuple[str, str, str]) -> (np.ndarray, np.ndarray):
    """
    change orientation of nifti image from any to LPS
    :param image: array of image
    :param voxel_size: voxel size of previous orientation
    :param affine: axcodes of nifti affine
    :return: nifti array in LPS orientation
    """
    flipped: np.ndarray = image.copy()
    if "L" in affine:
        sagittal: int = affine.index("L")
    else:
        sagittal: int = affine.index("R")
        flipped = np.flip(flipped, sagittal)
    if "P" in affine:
        coronal: int = affine.index("P")
    else:
        coronal: int = affine.index("A")
        flipped = np.flip(flipped, coronal)
    if "S" in affine:
        axial: int = affine.index("S")
    else:
        axial: int = affine.index("I")
        flipped = np.flip(flipped, axial)
    transposed: np.ndarray = flipped.transpose([sagittal, coronal, axial])
    transposed_vsize: np.ndarray = np.array([voxel_size[sagittal], voxel_size[coronal], voxel_size[axial]])
    return transposed, transposed_vsize


class Surface:
    """
    store information of clavicle surfaces
    """
    __surface_: np.ndarray
    __voxel_size: np.ndarray
    __side: str

    def __init__(self, segmentation_img: nib.Nifti1Image, clavicle_index: int, side: str):
        """
        :param segmentation_img: Nifti image of segmentation
        :param clavicle_index: id of clavicle in the segmentation
        :param side: side of clavicle
        """
        if side not in ["left", "right"]:
            raise ValueError("side must be 'left' or 'right'")
        self.__side = side
        affine: Tuple[str, str, str] = aff2axcodes(segmentation_img.affine)
        segmentation, self.__voxel_size = set_nifti_orientation(segmentation_img.get_fdata(),
                                                                segmentation_img.header["pixdim"][1:4], affine)
        self.__surface = self.__get_surface(segmentation, clavicle_index)

    def __get_xdir_surface(self, clavicle: np.ndarray) -> np.ndarray:
        """
        get all indices of clavicle voxels that have no neighbors to at least one side in x-direction
        :param clavicle: array including (binary) segmentation of clavicle
        :return: indices described above
        """
        original_1: np.ndarray = clavicle[1:, :, :]
        sub_1: np.ndarray = clavicle[:-1, :, :]
        res_1: np.ndarray = ((original_1 - sub_1) > 0).astype(np.int8)
        res_1 = np.append(res_1, np.zeros((1, clavicle.shape[1], clavicle.shape[2])), axis=0)
        original_2: np.ndarray = clavicle[:-1, :, :]
        sub_2: np.ndarray = clavicle[1:, :, :]
        res_2: np.ndarray = ((original_2 - sub_2) > 0).astype(np.int8)
        res_2 = np.append(res_2, np.zeros((1, clavicle.shape[1], clavicle.shape[2])), axis=0)
        return ((res_1 + res_2) > 0).astype(np.int8)

    def __get_ydir_surface(self, clavicle: np.ndarray) -> np.ndarray:
        """
        get all indices of clavicle voxels that have no neighbors to at least one side in y-direction
        :param clavicle: array including (binary) segmentation of clavicle
        :return: indices described above
        """
        original_1: np.ndarray = clavicle[:, 1:, :]
        sub_1: np.ndarray = clavicle[:, :-1, :]
        res_1: np.ndarray = ((original_1 - sub_1) > 0).astype(np.int8)
        res_1 = np.append(res_1, np.zeros((clavicle.shape[0], 1, clavicle.shape[2])), axis=1)
        original_2: np.ndarray = clavicle[:, :-1, :]
        sub_2: np.ndarray = clavicle[:, 1:, :]
        res_2: np.ndarray = ((original_2 - sub_2) > 0).astype(np.int8)
        res_2 = np.append(res_2, np.zeros((clavicle.shape[0], 1, clavicle.shape[2])), axis=1)
        return ((res_1 + res_2) > 0).astype(np.int8)

    def __get_zdir_surface(self, clavicle: np.ndarray) -> np.ndarray:
        """
        get all indices of clavicle voxels that have no neighbors to at least one side in z-direction
        :param clavicle: array including (binary) segmentation of clavicle
        :return: indices described above
        """
        original_1: np.ndarray = clavicle[:, :, 1:]
        sub_1: np.ndarray = clavicle[:, :, :-1]
        res_1: np.ndarray = ((original_1 - sub_1) > 0).astype(np.int8)
        res_1 = np.append(res_1, np.zeros((clavicle.shape[0], clavicle.shape[1], 1)), axis=2)
        original_2: np.ndarray = clavicle[:, :, :-1]
        sub_2: np.ndarray = clavicle[:, :, 1:]
        res_2: np.ndarray = ((original_2 - sub_2) > 0).astype(np.int8)
        res_2 = np.append(res_2, np.zeros((clavicle.shape[0], clavicle.shape[1], 1)), axis=2)
        return ((res_1 + res_2) > 0).astype(np.int8)

    def __filter_surface(self, surface: np.ndarray) -> np.ndarray:
        """
        remove parts within segmentation that do not belong to clavicle
        :param surface: surface with segments not belonging to clavicle
        :return: filtered surface
        """
        dbscan: DBSCAN = DBSCAN(eps=1.74)  # max_dist is sqrt(3) -> connected by neighboring corners
        labels: np.ndarray = dbscan.fit_predict(surface)
        unique = np.unique(labels)
        label = 0
        value = np.inf if self.__side == "left" else -np.inf
        for l in unique:
            fragment: np.ndarray = surface[labels == l]
            if self.__side == "left":
                val = np.min(fragment[:, 0])
                label = l if val < value else label
                value = min(val, value)
            else:
                val = np.max(fragment[:, 0])
                label = l if val > value else label
                value = max(val, value)
        return surface[labels == label]

    def __scale_surface(self, surface: np.ndarray) -> np.ndarray:
        """
        scale indices of surface voxels so that 1 unit corresponds to 1mm
        :param surface: voxel indices of surface
        :return: scaled surface
        """
        surface = surface.astype(np.float64)
        surface[:, 0] *= self.__voxel_size[0]
        surface[:, 1] *= self.__voxel_size[1]
        surface[:, 2] *= self.__voxel_size[2]
        return surface

    def __get_surface(self, segmentation: np.ndarray, clavicle_index: int):
        """
        get surface of clavicle from a segmentation (e.g. by TotalSegmentator)
        :param segmentation: array of segmentation, must at least include segmentations for a clavicle
        :param clavicle_index: index of clavicle in segmentation
        :return: arrays of surface voxels for both clavicles
        """
        clavicle_segmentation: np.ndarray = (segmentation == clavicle_index).astype(np.int8)
        offset: int = np.min(np.where(clavicle_segmentation > 0)[2])
        clavicle_seg: np.ndarray = clavicle_segmentation[:, :, offset:]
        surface = np.where((self.__get_xdir_surface(clavicle_seg) + self.__get_ydir_surface(clavicle_seg) + self.__get_zdir_surface(clavicle_seg)) > 0)
        z_surface: np.ndarray = surface[2]
        z_surface += offset
        filtered_surface: np.ndarray = self.__filter_surface(np.array([[surface[0][i], surface[1][i], z_surface[i]] for i in range(len(surface[0]))]))
        scaled_surface: np.ndarray = self.__scale_surface(filtered_surface)
        return scaled_surface

    def get_surface(self):
        return self.__surface.copy()

    def get_voxel_size(self):
        return self.__voxel_size

    def get_side(self):
        return self.__side


class InitialTransform:
    """
    class for storing surfaces and transformations for pca-based alignment
    """
    __neighbors_path: PathLike
    __surfaces_path: PathLike
    __pca_path: PathLike
    __data: Dict[str, Dict]

    def __init__(self, candidates: PathLike, neighbors_path: PathLike, surfaces_path: PathLike, pca_path: PathLike):
        """
        :param candidates: path to list of baseline candidates
        :param neighbors_path: path to pickled nearest neighbor graphs of baselines
        :param surfaces_path: path to npy-files of baseline surfaces
        :param pca_path: path to pickled pca transformations for baseline-based alignment
        """
        self.__neighbors_path = neighbors_path
        self.__surfaces_path = surfaces_path
        self.__pca_path = pca_path
        self.__data = self.__set_data(candidates)

    def __set_data(self, candidates_file: str) -> Dict[str, Dict]:
        """
        setup data dict containing information of all baseline candidates for initial alignment step
        :param candidates_file: path to csv with all candidates
        :return: the dict containing all information
        """
        candidates_df: pd.DataFrame = pd.read_csv(candidates_file)
        data = {}
        for i in range(len(candidates_df)):
            entry = candidates_df.iloc[i]
            chunk: str = entry["chunk"]
            id: int = entry["id"]
            side = entry["side"]  # new
            token: str = chunk[-1] + "_" + f"{id:04}"
            surface_path: str = f"surface_{chunk}_{id:04}_{side}.npy"
            surface = np.load(os.path.join(self.__surfaces_path, surface_path))
            clavicle_length = self.__get_length(surface)
            neighbors_path = f"NN_{chunk}_{id:04}_{side}.pkl"
            neighbors_file = open(os.path.join(self.__neighbors_path, neighbors_path), "rb")
            nearest_neighbors: NearestNeighbors = pickle.load(neighbors_file)
            neighbors_file.close()
            pca_path: str = os.path.join(self.__pca_path, f"PCA_{chunk}_{id:04}_{side}.pkl")
            data[token] = {"surface": surface,
                           "clavicle_length": clavicle_length,
                           "nearest_neighbors": nearest_neighbors,
                           "pca_path": pca_path}
        return data

    def __shift(self, clavicle: np.ndarray, side: str) -> np.ndarray:
        """
        shift clavicle such that their axis-aligned bounding box is rooted in the origin
        :param clavicle: positions of surface points of clavicle
        :param side: of the clavicle (left or right)
        :return: shifted clavicle surface
        """
        y_shift = np.min(clavicle[:, 1])
        z_shift = np.min(clavicle[:, 2])
        if side == "left":
            x_shift = np.min(clavicle[:, 0])
        else:  # right
            x_shift = np.max(clavicle[:, 0])
        shifted: np.ndarray = np.zeros(clavicle.shape)
        shifted[:, 0] = clavicle[:, 0] - x_shift
        shifted[:, 1] = clavicle[:, 1] - y_shift
        shifted[:, 2] = clavicle[:, 2] - z_shift
        return shifted

    def __get_length(self, clavicle: np.ndarray) -> float:
        """
        compute (approximate) length of the available clavicle frgament
        :param clavicle: surface of clavicle fragment
        :return: the length
        """
        min = np.min(clavicle[:, 0])
        max = np.max(clavicle[:, 0])
        min_points = clavicle[clavicle[:, 0] == min]
        max_points = clavicle[clavicle[:, 0] == max]
        mean_min = np.mean(min_points, axis=0)
        mean_max = np.mean(max_points, axis=0)
        cl_length = np.linalg.norm(mean_max - mean_min)
        return cl_length

    def __get_distance(self, neigh_estimator: NearestNeighbors, clavicle: np.ndarray) -> float:
        """
        compute distance of a clavicle to another using Nearest Neighbors
        :param neigh_estimator: Nearest Neighbors object where the clavicle is matched to
        :param clavicle: surface of clavicle fragment
        :return: distance
        """
        neigh_arr = neigh_estimator.kneighbors(clavicle, n_neighbors=1)
        dist = np.sum(neigh_arr[0]) / len(clavicle)
        return dist

    def __find_init_pca(self, clavicle: np.ndarray, voxel_size: np.ndarray) -> str:
        """
        find the best matching baseline to get initial pca transformation
        :param clavicle: surface of available clavicle fragment from CT image
        :param voxel_size: voxel size of CT image where clavicle surface was extracted from
        :return: path to pickled pca object
        """
        rad: float = 2 * np.linalg.norm(voxel_size)
        neigh_clavic = NearestNeighbors(n_neighbors=None, radius=rad).fit(clavicle)
        len_clavic = self.__get_length(clavicle)
        candidate_key = ""
        min_dist = np.inf
        for key in self.__data:
            entry = self.__data[key]
            len_c = entry["clavicle_length"]
            if len_c > len_clavic:
                neigh = entry["nearest_neighbors"]
                dist = self.__get_distance(neigh, clavicle)
            else:
                dist = self.__get_distance(neigh_clavic, entry["surface"])
            if dist < min_dist:
                min_dist = dist
                candidate_key = key
        candidate = self.__data[candidate_key]
        return candidate["pca_path"]

    def __flip_shift(self, transformed_clavic: np.ndarray, side: str, pca: PCA) -> np.ndarray:
        """
        flip clavicle such that sternal ends are on the same side if needed and shift it to be aligned with yz-plane
        :param transformed_clavic: points of clavicle surface where pca has already been applied to
        :param side: of the clavicle (left or right)
        :param pca: pca transformation that was applied to the clavicle surface points
        :return: shifted and flipped clavicle
        """
        origin: np.ndarray = pca.transform(np.array([[0., 0., 0.]]))
        if side == "left":
            if origin[0, 0] > 0:
                transformed_clavic[:, 0] *= -1
            transformed_clavic[:, 0] -= np.min(transformed_clavic[:, 0])
        if side == "right":
            if origin[0, 0] < 0:
                transformed_clavic[:, 0] *= -1
            transformed_clavic[:, 0] -= np.max(transformed_clavic[:, 0])
        return transformed_clavic

    def apply_init_pca(self, surface: Surface) -> np.ndarray:
        """
        find initial transformation and apply it to the clavicle surface
        :param surface: surface object of clavicle
        :return: transformed positions of points on clavicle surface
        """
        voxel_size: np.ndarray = surface.get_voxel_size()
        side: str = surface.get_side()
        clavicle: np.ndarray = self.__shift(surface.get_surface(), side)
        if side == "right":
            clavicle[:, 0] *= -1
        pca_path: str = self.__find_init_pca(clavicle, voxel_size)
        pca_file = open(pca_path, "rb")
        pca: PCA = pickle.load(pca_file)
        pca_file.close()
        transformed_clavic: np.ndarray = pca.transform(clavicle)
        flip_shift_clavic: np.ndarray = self.__flip_shift(transformed_clavic, side, pca)
        return flip_shift_clavic


class ClavicleAligner:
    """
    align clavicles using PCA
    """
    __voxel_size: np.ndarray
    __surface_obj: Surface
    __surface: np.ndarray
    __sternal_end: np.ndarray
    __side: str
    __max_steps: int
    __title: str
    __pca_list: List[PCA]
    __R_y: np.ndarray

    def __init__(self, surface_obj: Surface, init_finder: InitialTransform, max_steps: int = 5):
        """
        :param surface_obj: object that contains information about the clavicle surface
        :param init_finder: object where information for initial pca transformations in alignment process is stored
        :param max_steps: maximum number of iterations to align clavicle in each step
        """
        self.__side = surface_obj.get_side()
        self.__surface_obj = surface_obj
        self.__surface = self.__surface_obj.get_surface()
        self.__voxel_size = self.__surface_obj.get_voxel_size()
        self.__sternal_end = self.__create_pca_fragment(init_finder)
        self.__max_steps = max_steps
        self.__pca_list = []
        self.__fit_pca()
        self.__R_y = np.array([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])

    def __create_pca_fragment(self, init_finder: InitialTransform) -> np.ndarray:
        """
        create the pca fragment from the clavicle surface that will be used for alignment
        :param init_finder: finder object for finding initial pca transformation
        :return: the fragment as array
        """
        init_align_surface: np.ndarray = init_finder.apply_init_pca(self.__surface_obj)
        min_p: float = np.min(init_align_surface[:, 0])
        max_p: float = np.max(init_align_surface[:, 0])
        bins = np.max(np.array([2, int(abs(max_p - min_p) / 2.)]))
        edge_1, edge_2 = self.__width_from_hist(init_align_surface[:, 0], bins)
        if edge_1 < edge_2:
            edge_2 = np.min([10.2, edge_2])
            fragment: np.ndarray = self.__surface[np.where(init_align_surface[:, 0] < edge_2)]
        else:
            edge_2 = np.max([-10.2, edge_2])
            fragment: np.ndarray = self.__surface[np.where(init_align_surface[:, 0] >= edge_2)]
        return fragment

    def align(self, threshold: float = 1e-3, se_len_dist = 30.):
        """
        align clavicle by applying pca iteratively
        :param threshold: minimal difference in similarity
        :param se_len_dist: length of sternal end to consider for distance to baseline
        """
        inv_threshold: float = 1. - threshold
        curr_similarity: float = 0
        lengths: List[float] = []
        step: int = 0
        while (step < self.__max_steps) and (curr_similarity < inv_threshold):
            se_len: float = self.__iterate_pca(2)
            lengths.append(se_len)
            curr_similarity = self.__get_similarity()
            step += 1
        pca = self.__pca_list[-1]
        self.__unify_pca(pca)
        self.__surface = pca.transform(self.__surface)
        self.__set_rotation()
        return self.__get_baseline_distance(se_len_dist)

    def __get_similarity(self):
        """
        measure how much current PCA changes orientation of pca fragment
        """
        curr_pca: PCA = self.__pca_list[-1]
        applied = np.array([[0., 0., 1.]]) @ curr_pca.components_.T
        return abs(applied[-1, -1])

    def __iterate_pca(self, dim: int):
        """
        iteration step in which pca is applied to sternal end
        :param dim: in which direction to cut off the sternal end
        """
        pca = self.__pca_list[-1]
        self.__unify_pca(pca)

        self.__surface = pca.transform(self.__surface)
        self.__sternal_end, se_len = self.__cut_transformed(dim)
        self.__fit_pca()
        return se_len

    def __unify_pca(self, pca: PCA) -> None:
        """
        prevent change of right handed coordinate system to left handed coordinate system
        :param pca: PCA object
        """
        det = np.linalg.det(pca.components_.T)
        if det < 0:
            pca.components_[0] *= -1

    def __cut_transformed(self, dim: int) -> (np.ndarray, float):
        """
        cut off sternal end from transformed clavicle surface
        :param dim: in which direction to cut off the sternal end
        :return: new sternal end
        """
        min: float = np.min(self.__surface[:, dim])
        max: float = np.max(self.__surface[:, dim])
        bins = np.max(np.array([2, int(abs(max - min) / 2.)]))
        edge_1, edge_2 = self.__width_from_hist(self.__surface[:, dim], bins)
        if edge_1 < edge_2:
            edge_2 = np.min([edge_1 + 8.2, edge_2])
            edge_2 = np.max([edge_1 + 3, edge_2])
            return self.__surface[np.where(self.__surface[:, dim] < edge_2)], abs(edge_1-edge_2)
        else:
            edge_2 = np.max([edge_1 - 8.2, edge_2])
            edge_2 = np.min([edge_1 - 3, edge_2])
            return self.__surface[np.where(self.__surface[:, dim] >= edge_2)], abs(edge_1-edge_2)

    def __width_from_hist(self, array: np.ndarray, bins: int) -> (float, float):
        """
        get outer edges of new sternal end
        :param array: projection of clavicle surface to create histogram from
        :param bins: number of bins for histogram
        :return: edges for sternal end
        """
        hist: Tuple[np.ndarray, np.ndarray] = np.histogram(array, bins=bins)
        max_bins: List[int] = self.__get_max_bins(hist)
        if abs(np.min(array)) < abs(np.max(array)):  # sternal end left, edge_1 < edge_2, find values < edge_2
            max_bin: int = min(max_bins)
            while max_bin + 1 in max_bins:  # consider bins of same height next to each other
                max_bin += 1
            edge_1: float = hist[1][0]
            edge2_idx: int = min(len(hist[1]) - 1, max_bin + 2)  # outermost or one extra bin plus right bin edge
        else:  # sternal end right, edge_1 > edge_2, find values >= edge_2
            max_bin: int = max(max_bins)
            while max_bin - 1 in max_bins:  # consider bins of same height next to each other
                max_bin -= 1
            edge_1: float = hist[1][-1]
            edge2_idx: int = max(0, max_bin - 1)  # left edge of one extra bin or outermost bin
        edge_2: float = hist[1][edge2_idx]
        return edge_1, edge_2

    def __get_max_bins(self, hist: Tuple[np.ndarray, np.ndarray]) -> List[int]:
        """
        get bins that are local maxima in histogram
        :param hist: histogram
        :return: list of bin indices
        """
        max_bins: List[int] = []
        for i in range(1, len(hist[0]) - 1):
            prev: int = hist[0][i - 1]
            next: int = hist[0][i + 1]
            if (hist[0][i] >= prev) and (hist[0][i] >= next):
                max_bins.append(i)
        if hist[0][0] > hist[0][1]:
            max_bins.append(0)
        if hist[0][-1] > hist[0][-2]:
            max_bins.append(len(hist[0]) - 1)
        if len(hist[0]) == 2 and hist[0][0] == hist[0][1]:
            max_bins.append(0)
            max_bins.append(1)
        return max_bins

    def __fit_pca(self):
        """
        fit pca to current sternal end
        """
        pca = PCA(n_components=3)
        pca.fit(self.__sternal_end)
        self.__pca_list.append(pca)

    def __set_rotation(self):
        """
        find rotation around y axis so that sternal end will be at z>0
        rotation will not be applied here!
        """
        if abs(np.min(self.__surface[:, 2])) < np.max(self.__surface[:, 2]):  # sternal end at z<0
            self.__R_y[0, 0] = self.__R_y[2, 2] = -1.  # rotate 180° around y-axis


    def __rotate_z(self, sternal_end):
        """
        add rotation around z-axis such that yz-plane is most similar to axial plane
        :param sternal_end: sternal end fragment
        :return: rotated sternal end
        """
        n_ = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        for p in self.__pca_list:
            n_ = n_ @ p.components_.T
        n_ = (self.__R_y @ n_.transpose([1, 0])).transpose([1, 0])

        ax = np.array([0., 0., 1.])
        target = np.array([0., 1., 0.])

        v = n_[2]
        proj_v = v - np.dot(ax, v) * ax
        proj_v /= np.linalg.norm(proj_v)

        cos = np.dot(proj_v, target)
        sin = np.dot(ax, np.cross(proj_v, target))

        R = np.array([[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]])

        r = (R @ proj_v.T).T
        if np.dot(r, target) < 0:
            R_ = np.array([[-1.,  0., 0.], [0., -1., 0.], [0.,  0., 1.]])
            R = R_ @ R

        sternal_end_ = (R @ sternal_end.T).T
        return sternal_end_

    def __distance_prep(self) -> np.ndarray:
        """
        adapt shift and rotation of sternal end such that they are comparable to aligned baselines
        :return: aligned surface as array
        """
        # unify orientation of clavicle and shift it to z=0
        surface = (self.__R_y @ self.__surface.transpose([1, 0])).transpose([1, 0])
        min_offset_z: float = abs(np.min(surface[:, 2]))
        max_offset_z: float = abs(np.max(surface[:, 2]))
        surface[:, 2] -= min(min_offset_z, max_offset_z)
        # additional rotation around z-axis as in interpolation
        surface = self.__rotate_z(surface)
        return surface

    def __get_baseline_distance(self, sternal_end_len):
        """
        compute distance to best matching baseline as min of double sided distance
        :param sternal_end_len: length of the considered fragment (if None, no distance will be computed)
        :return: the distance to the best matching baseline
        """
        if sternal_end_len is not None:
            clavicle = self.__distance_prep()
            clavicle = clavicle[clavicle[:, 2] >= -sternal_end_len]
            neigh_clavic = NearestNeighbors(n_neighbors=None).fit(clavicle)
            d = np.inf
            baselines = [f for f in ALIGNED_SURFACES_DIR.iterdir() if self.__side in f.name]
            for b in baselines:
                baseline = np.load(b)
                baseline = baseline[baseline[:, 2] >= -sternal_end_len]
                kneigh_baseline = NearestNeighbors(n_neighbors=None).fit(baseline).kneighbors(clavicle, n_neighbors=1)
                kneigh_clavic = neigh_clavic.kneighbors(baseline, n_neighbors=1)
                dist_b = np.mean(kneigh_baseline[0])
                dist_c = np.mean(kneigh_clavic[0])
                if dist_b < d:
                    d = dist_b
                if dist_c < d:
                    d = dist_c
            return d
        return None

    def get_side(self) -> str:
        return self.__side

    def get_surface(self) -> np.ndarray:
        return self.__surface

    def get_sternal_end(self) -> np.ndarray:
        return self.__sternal_end

    def get_pca_list(self) -> List[PCA]:
        return self.__pca_list

    def get_voxel_size(self):
        return self.__voxel_size

    def get_rotations(self):
        return self.__R_y

    def get_title(self):
        return self.__title

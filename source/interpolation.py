import numpy as np
from typing import List, Tuple
from roi import ROI
import nibabel as nib
from nibabel import aff2axcodes
from alignment import ClavicleAligner, set_nifti_orientation
from sklearn.decomposition import PCA


def interpolate_linear(roi_voxels: np.ndarray, original: np.ndarray, axis: int = 2) -> np.ndarray:
    """
    use linear interpolation across specified axis to find voxel values within roi box
    :param roi_voxels: positions of voxels in roi box
    :param original: original image of CT scan
    :param axis: axis to interpolate across
    :return: roi box with linear interpolated values
    """
    roi_voxels_offset, extended_original = extend_original(roi_voxels, original.copy())
    for point in roi_voxels_offset:
        posn: float = point[axis]
        local_posn: float = posn - int(posn)
        x_0: np.ndarray = point.astype(int)
        x_0[axis] = int(posn)
        x_1: np.ndarray = point.astype(int)
        x_1[axis] = int(posn) + 1
        value: float = ((1 - local_posn) * extended_original[x_0[0], x_0[1], x_0[2]]
                        + local_posn * extended_original[x_1[0], x_1[1], x_1[2]])
        point[-1] = value
    return roi_voxels_offset


def interpolate_trilinear(roi_voxels: np.ndarray, original: np.ndarray) -> np.ndarray:
    """
    use trilinear interpolation to find voxel values within roi box
    :param roi_voxels: positions of voxels in roi box
    :param original: original image of CT scan
    :return: roi box with trilinear interpolated values
    """
    roi_voxels_offset, extended_original = extend_original(roi_voxels, original.copy())
    for point in roi_voxels_offset:
        posn: np.ndarray = point[:-1]
        local_posn: np.ndarray = np.array([posn[0] - int(posn[0]), posn[1] - int(posn[1]), posn[2] - int(posn[2])])
        x_cell = [int(posn[0]), int(posn[0]) + 1]
        y_cell = [int(posn[1]), int(posn[1]) + 1]
        z_cell = [int(posn[2]), int(posn[2]) + 1]
        value = 0.
        for x in x_cell:
            x_ = x - x_cell[0]
            for y in y_cell:
                y_ = y - y_cell[0]
                for z in z_cell:
                    z_ = z - z_cell[0]
                    value += (extended_original[x, y, z]
                              * (1 - local_posn[0]) ** (1 - x_)
                              * (1 - local_posn[1]) ** (1 - y_)
                              * (1 - local_posn[2]) ** (1 - z_)
                              * local_posn[0] ** x_
                              * local_posn[1] ** y_
                              * local_posn[2] ** z_)  # trilinear interpolation
        point[-1] = value
    return roi_voxels_offset


def interpolate_nearest_neighbor(roi_voxels: np.ndarray, original: np.ndarray) -> np.ndarray:
    """
    use nearest neighbor interpolation to find voxel values within roi box
    :param roi_voxels: positions of voxels in roi box
    :param original: original image of CT scan
    :return: roi box with nearest neighbor interpolated values
    """
    roi_voxels_offset, extended_original = extend_original(roi_voxels, original.copy())
    for point in roi_voxels_offset:
        posn: np.ndarray = point[:-1]
        x_cell = [int(posn[0]), int(posn[0]) + 1]
        y_cell = [int(posn[1]), int(posn[1]) + 1]
        z_cell = [int(posn[2]), int(posn[2]) + 1]
        edge_points: List[np.ndarray] = []
        distances: List[float] = []
        for x in x_cell:
            for y in y_cell:
                for z in z_cell:
                    edge_point = np.array([x, y, z])
                    edge_points.append(edge_point)
                    distances.append(np.linalg.norm(posn - edge_point))
        min_dist_index: int = distances.index(min(distances))
        min_dist_point: np.ndarray = edge_points[min_dist_index]
        point[-1] = extended_original[min_dist_point[0], min_dist_point[1], min_dist_point[2]]
    return roi_voxels_offset


def extend_original(roi_voxels: np.ndarray, original: np.ndarray) -> (np.ndarray, np.ndarray):
    """
    add a padding filled with air HU values to the original image if roi volume sticks out of CT image
    :param roi_voxels: positions of roi voxels
    :param original: original CT image to sample HU values from
    :return: roi voxel positions adapted to new CT image size and extended CT image
    """
    min_im: float = np.min(original)
    extended_image: np.ndarray = original.copy()
    offset: np.ndarray = np.zeros(4)  # extra column for later roi values
    for i in range(3):
        max_val: int = int(np.max(roi_voxels[:, i])) + 1
        min_val: int = int(np.min(roi_voxels[:, i]))
        min_val -= 1 if min_val < 0 else 0
        if extended_image.shape[i] <= max_val:
            extended_image = np.swapaxes(extended_image, 0, i)
            block_shape = (max_val - (extended_image.shape[0] - 1), extended_image.shape[1], extended_image.shape[2])
            block: np.ndarray = np.full(block_shape, min_im)
            extended_image = np.concatenate((extended_image, block), axis=0)
            extended_image = np.swapaxes(extended_image, 0, i)
        if min_val < 0:
            extended_image = np.swapaxes(extended_image, 0, i)
            block_shape = (abs(min_val), extended_image.shape[1], extended_image.shape[2])
            block: np.ndarray = np.full(block_shape, min_im)
            extended_image = np.concatenate((block, extended_image), axis=0)
            offset[i] = block_shape[0]
            extended_image = np.swapaxes(extended_image, 0, i)
    return roi_voxels + offset, extended_image


class ROIGenerator:
    """
    class for generating aligned ROI box
    """
    __clavicle_aligner: ClavicleAligner
    __image: np.ndarray
    __sternal_end: int
    __z_offset: float
    __combined_matrix: np.ndarray
    __combined_offset: float
    __roi: ROI

    def __init__(self, aligner: ClavicleAligner, nifti_image: nib.Nifti1Image):
        """
        :param aligner: aligner object of pca application
        :param nifti_image: original nifti image of CT scan
        """
        affine: Tuple[str, str, str] = aff2axcodes(nifti_image.affine)
        self.__roi = ROI(side=aligner.get_side())
        self.__clavicle_aligner = aligner
        self.__image, self.__voxel_size = set_nifti_orientation(nifti_image.get_fdata(),
                                                                nifti_image.header["pixdim"][1:4], affine)
        self.__z_offset = self.__set_offset()
        self.__combined_matrix, self.__combined_offset = self.__combine_pca()  # for inverse pca application, compare to sklearn.decomposition.PCA.inverse_transform

    def __set_offset(self):
        """
        intialize z_offset for roi box
        """
        clavicle: np.ndarray = self.__clavicle_aligner.get_surface()
        min_offset_z: float = abs(np.min(clavicle[:, 2]))
        max_offset_z: float = abs(np.max(clavicle[:, 2]))
        if min_offset_z < max_offset_z:  # sternal end at z<0
            return min_offset_z
        else:
            return max_offset_z

    def __combine_pca(self) -> (np.ndarray, float):
        """
        combine all pcas into one transformation and one offset matrix for inverse pca application
        inverse pca application: pca(x) = x @ pca.components_ + pca.mean_
        :return: combined transformation matrix and offset matrix
        """
        pca_list: List[PCA] = self.__clavicle_aligner.get_pca_list()
        prev_pca: PCA = pca_list[0]
        offset: float = prev_pca.mean_.copy()
        matrix: np.ndarray = prev_pca.components_
        for pca in pca_list[1:]:
            offset += np.matmul(pca.mean_, matrix)
            matrix = np.matmul(pca.components_, matrix)
        return matrix, offset

    def __transform_roi(self, box: np.ndarray, resolution: Tuple[float, float, float], z_offset: float) -> (np.ndarray,
                                                                                                            np.ndarray):
        """
        transform roi to original space
        :param box: empty box for roi
        :param resolution: resolution of roi box to calculate voxel positions
        :param z_offset: offset in z direction orthogonal to sternal end plane
        :return: array of all indices in roi box and corresponding to original space aligned box
        """
        indices: Tuple[np.ndarray, np.ndarray, np.ndarray] = np.where(box == 0)
        indices_arr: np.ndarray = np.array(
            [[indices[0][i], indices[1][i], indices[2][i]] for i in range(len(indices[0]))])
        indices_scaled = indices_arr.astype(np.float64)
        indices_scaled[:, 0] *= resolution[0]
        indices_scaled[:, 1] *= resolution[1]
        indices_scaled[:, 2] *= resolution[2]
        shifted_box: np.ndarray = self.__shift_flip(indices_scaled, z_offset)

        aligned_roi: np.ndarray = np.matmul(shifted_box, self.__combined_matrix)
        rot_box = self.__rotate_z(aligned_roi) + self.__combined_offset
        rescaled_roi: np.ndarray = self.__rescale(rot_box)

        empty_roi: np.ndarray = np.c_[rescaled_roi, np.zeros(len(indices[0]))]  # add column for values in voxels
        return indices_arr, empty_roi

    def __rotate_z(self, box):
        """
        add rotation around z-axis such that yz-plane is most similar to axial plane
        :param box: positions of roi box voxels
        :return: positions of roi box voxels after rotation
        """
        n = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        n_ = n @ self.__combined_matrix

        ax = n_[2]
        u_ = np.array([0., 0., 1.])
        target_y = u_ - np.dot(ax, u_) * ax
        target_y /= np.linalg.norm(target_y)

        cos = np.dot(n_[1], target_y)
        sin = np.dot(n_[2], np.cross(n_[1], target_y))
        R = np.array([[ax[0]**2*(1-cos)+cos, ax[0]*ax[1]*(1-cos)-ax[2]*sin, ax[0]*ax[2]*(1-cos)+ax[1]*sin],
                      [ax[0]*ax[1]*(1-cos)+ax[2]*sin, ax[1]**2*(1-cos)+cos, ax[1]*ax[2]*(1-cos)-ax[0]*sin],
                      [ax[0]*ax[2]*(1-cos)-ax[1]*sin, ax[1]*ax[2]*(1-cos)+ax[0]*sin, ax[2]**2*(1-cos)+cos]])

        r = (R @ n_[1].T).T
        if np.dot(r, np.array([0, 0, 1])) < 0:
            cos = np.cos(np.pi)
            sin = np.sin(np.pi)
            R_ = np.array([[ax[0] ** 2 * (1 - cos) + cos, ax[0] * ax[1] * (1 - cos) - ax[2] * sin,
                           ax[0] * ax[2] * (1 - cos) + ax[1] * sin],
                          [ax[0] * ax[1] * (1 - cos) + ax[2] * sin, ax[1] ** 2 * (1 - cos) + cos,
                           ax[1] * ax[2] * (1 - cos) - ax[0] * sin],
                          [ax[0] * ax[2] * (1 - cos) - ax[1] * sin, ax[1] * ax[2] * (1 - cos) + ax[0] * sin,
                           ax[2] ** 2 * (1 - cos) + cos]])
            R = R_ @ R

        b_ = (R @ box.T).T
        return b_

    def __shift_flip(self, indices: np.ndarray, z_offset: float) -> np.ndarray:
        """
        shift and rotate roi box to fit roi in transformed space
        :param indices: indices of voxels in roi box
        :param z_offset: offset in z direction orthogonal to sternal end plane
        :return: shifted and rotated roi box
        """
        x_size: int = np.max(indices[:, 0]) - np.min(indices[:, 0])
        y_size: int = np.max(indices[:, 1]) - np.min(indices[:, 1])
        z_size: int = np.max(indices[:, 2]) - np.min(indices[:, 2])
        shifted_box: np.ndarray = indices - np.array([x_size / 2, y_size / 2, z_size - self.__z_offset])
        shifted_box[:, 2] += z_offset

        R_y = self.__get_R_y()
        rotated_box: np.ndarray = (R_y @ shifted_box.transpose([1, 0])).transpose([1, 0])
        return rotated_box

    def __rescale(self, aligned_roi: np.ndarray) -> np.ndarray:
        """
        rescale roi box to voxel size in original space
        :param aligned_roi: aligned roi voxel positions to be rescaled to original space
        :return: rescaled roi box
        """
        aligned_roi[:, 0] /= self.__voxel_size[0]
        aligned_roi[:, 1] /= self.__voxel_size[1]
        aligned_roi[:, 2] /= self.__voxel_size[2]
        return aligned_roi

    def __get_R_y(self) -> (np.ndarray, np.ndarray):
        """
        get rotation matrix for rotating sternal end to front of roi box
        :return: rotation matrix
        """
        R_y = self.__clavicle_aligner.get_rotations()
        return R_y

    def __interpolate(self, rotated_roi: np.ndarray, method: str) -> np.ndarray:
        """
        apply trilinear or nearest-neighbor interpolation to rotated roi box
        :param rotated_roi: roi box aligned to original space
        :param method: interpolation method ("trilinear" | "nearest")
        :return: roi box with interpolated values
        """
        if method == "trilinear":
            return interpolate_trilinear(rotated_roi, self.__image)
        elif method == "nearest":
            return interpolate_nearest_neighbor(rotated_roi, self.__image)
        else:
            raise ValueError("method must be 'trilinear' or 'nearest'")

    def __map_interpolation_to_roi(self, interpolated_roi: np.ndarray, indices_roi: np.ndarray,
                                   roi: np.ndarray) -> np.ndarray:
        """
        map interpolated voxel values in aligned box to original roi box
        :param interpolated_roi: roi box in original space
        :param indices_roi: voxel indices in roi box
        :param roi: original roi box
        :return: roi box including interpolated voxel values from original space
        """
        for i in range(len(indices_roi)):
            index = indices_roi[i]
            value = interpolated_roi[i, -1]
            roi[index[0], index[1], index[2]] = value
        return roi

    def create_roi(self, box_shape: Tuple[int, int, int] = (64, 64, 64),
                   voxel_size: Tuple[float, float, float] = (1., 1., 1.),
                   z_offset: float = 0., interpolation_method: str = "trilinear"):
        """
        create roi box by aligning it to original space and using trilinear interpolation to find voxel values
        :param box_size: size of roi box in mm * mm * mm, each value should be integer-divisible by corresponding voxel size value
        :param voxel_size: voxel size of roi box in mm * mm * mm
        :param z_offset: offset orthogonal to clavicle in mm
        :param interpolation_method: trilinear or nearest neighbor interpolation ("trilinear" | "nearest")
        """
        roi: np.ndarray = np.zeros(box_shape)
        indices_roi, rotated_roi = self.__transform_roi(roi, voxel_size, z_offset)
        interpolated_roi: np.ndarray = self.__interpolate(rotated_roi, interpolation_method)
        roi_result: np.ndarray = self.__map_interpolation_to_roi(interpolated_roi, indices_roi, roi)
        self.__roi.set_roi(roi_result, voxel_size)

    def get_roi(self) -> ROI:
        return self.__roi


class NaiveROIGenerator:
    """
    class for generating not-aligned ROI box
    """
    __image: np.ndarray
    __voxel_size: np.ndarray
    __left_segmentation: np.ndarray
    __right_segmentation: np.ndarray
    __left_roi: ROI
    __right_roi: ROI
    __left_index: int
    __right_index: int

    def __init__(self, nifti_image: nib.Nifti1Image, segmentation_left: nib.Nifti1Image,
                 segmentation_right: nib.Nifti1Image,
                 left_index: int = 1, right_index: int = 1):
        """
        :param nifti_image: original nifti image of CT scan
        :param segmentation_left: left segmentation
        :param segmentation_right: right segmentation
        :param left_index: index of left clavicle in left segmentation
        :param right_index: index of right clavicle in right segmentation
        """
        affine: Tuple[str, str, str] = aff2axcodes(nifti_image.affine)
        self.__image, self.__voxel_size = set_nifti_orientation(nifti_image.get_fdata(),
                                                                nifti_image.header["pixdim"][1:4], affine)
        self.__left_segmentation, vs_l = set_nifti_orientation(segmentation_left.get_fdata(),
                                                               segmentation_left.header["pixdim"][1:4], affine)
        self.__right_segmentation, vs_r = set_nifti_orientation(segmentation_right.get_fdata(),
                                                                segmentation_right.header["pixdim"][1:4], affine)
        self.__left_roi = ROI(side="left")
        self.__right_roi = ROI(side="right")
        self.__left_index = left_index
        self.__right_index = right_index

    def __shift(self, roi_box: np.ndarray, side: str) -> (np.ndarray, np.ndarray):
        """
        shift clavicle such that their axis-aligned bounding box is rooted in the origin
        :param roi_box: 3D array of roi volume
        :param side: of clavicle (left or right)
        :return: indices of voxels in roi volume and positions in the original image of roi voxels
        """
        roi_indices: Tuple[np.ndarray, np.ndarray, np.ndarray] = np.where(roi_box == 0)
        roi_indices_arr: np.ndarray = np.array([[roi_indices[0][i], roi_indices[1][i], roi_indices[2][i]]
                                                for i in range(len(roi_indices[0]))])
        roi_positions: np.ndarray = roi_indices_arr.copy()

        if side == "left":
            seg: Tuple = np.where(self.__left_segmentation == self.__left_index)
            x_shift: int = np.min(seg[0])
            roi_positions[:, 0] += x_shift
        if side == "right":
            seg: Tuple = np.where(self.__right_segmentation == self.__right_index)
            x_shift: int = np.max(seg[0])
            roi_positions[:, 0] += (x_shift - np.max(roi_indices_arr[:, 0]))
        y_shift: int = np.min(seg[1])
        z_shift: int = np.min(seg[2])
        roi_positions[:, 1] += y_shift
        roi_positions[:, 2] += z_shift
        return roi_indices_arr, roi_positions

    def __scale(self, shifted_box: np.ndarray, side: str, axis: int, factor: float) -> np.ndarray:
        """
        scale positions of roi volume to original space
        :param shifted_box: roi voxel positions
        :param side: of the clavicle (left or right)
        :param axis: where scaling should be applied to
        :param factor: scaling factor (computed from ratio of voxel sizes)
        :return: scaled positions of roi voxels
        """
        min_axis: int = np.min(shifted_box[:, axis])
        max_axis: int = np.max(shifted_box[:, axis])
        shifted_box[:, axis] -= min_axis
        shifted_box[:, axis] *= factor
        if axis == 0 and side == "right":
            max_shifted: float = np.max(shifted_box[:, axis])
            shifted_box[:, axis] += (max_axis - max_shifted)
        else:
            shifted_box[:, axis] += min_axis
        return shifted_box

    def __add_offset(self, shifted_box: np.ndarray, offset: Tuple[int, int, int], interpolation_method: str,
                     side: str, axis: int) -> np.ndarray:
        """
        add offset to the roi to account for inaccurate segmentations
        :param shifted_box: roi box after applying shift method
        :param offset: the offset to add to the roi
        :param interpolation_method: the interpolation method (trilinear, linear, nearest, None)
        :param side: of the clavicle (left or right)
        :param axis: where the offset should be applied in case of interslice linear interpolation
        :return: roi volume shifted by the offset
        """
        if side == "left":
            os = list(offset)
            os[0] *= -1
            offset = tuple(os)

        tmp_offset = [offset[0], -offset[1], -offset[2]]
        if interpolation_method in ["trilinear", "nearest"]:
            shifted_box = shifted_box.astype(np.float64)
            tmp_offset = [offset[0] * self.__voxel_size[0], -offset[1] * self.__voxel_size[1],
                          -offset[2] * self.__voxel_size[2]]
        if interpolation_method == "linear":
            shifted_box = shifted_box.astype(np.float64)
            tmp_offset[axis] *= self.__voxel_size[axis]

        shifted_box[:, 0] += tmp_offset[0]
        shifted_box[:, 1] += tmp_offset[1]
        shifted_box[:, 2] += tmp_offset[2]
        return shifted_box

    def __interpolate(self, shifted_box: np.ndarray, interpolation_method: str, side: str,
                      voxel_size: Tuple[float, float, float], axis: int) -> np.ndarray:
        """
        apply interpolation to fill roi volume
        :param shifted_box: roi volume shifted by the offset
        :param interpolation_method: the interpolation method
        :param side: of the clavicle (left or right)
        :param voxel_size: target voxel size of roi volume
        :param axis: where linear interpolation is applied
        :return: interpolated values for roi
        """
        if interpolation_method == "trilinear":
            scaled: np.ndarray = self.__scale(shifted_box, side, 0, voxel_size[0] / self.__voxel_size[0])
            scaled = self.__scale(scaled, side, 1, voxel_size[1] / self.__voxel_size[1])
            scaled = self.__scale(scaled, side, 2, voxel_size[2] / self.__voxel_size[2])
            scaled = np.c_[scaled, np.zeros(len(scaled[:, 0]))]
            return interpolate_trilinear(scaled, self.__image)
        elif interpolation_method == "nearest":
            scaled: np.ndarray = self.__scale(shifted_box, side, 0, voxel_size[0] / self.__voxel_size[0])
            scaled = self.__scale(scaled, side, 1, voxel_size[1] / self.__voxel_size[1])
            scaled = self.__scale(scaled, side, 2, voxel_size[2] / self.__voxel_size[2])
            scaled = np.c_[scaled, np.zeros(len(scaled[:, 0]))]
            return interpolate_nearest_neighbor(scaled, self.__image)
        elif interpolation_method == "linear":
            scaled: np.ndarray = self.__scale(shifted_box, side, axis, voxel_size[axis] / self.__voxel_size[axis])
            scaled = np.c_[scaled, np.zeros(len(scaled[:, 0]))]
            return interpolate_linear(scaled, self.__image, axis)
        else:  # no interpolation
            scaled: np.ndarray = np.c_[shifted_box, np.zeros(len(shifted_box[:, 0]))]
            return interpolate_nearest_neighbor(scaled, self.__image)

    def __map_interpolation_to_roi(self, interpolated_roi: np.ndarray, indices_roi: np.ndarray,
                                   roi: np.ndarray) -> np.ndarray:
        """
        map interpolated voxel values in aligned box to original roi box
        :param interpolated_roi: roi box in original space
        :param indices_roi: voxel indices in roi box
        :param roi: original roi box
        :return: roi box including interpolated voxel values from original space
        """
        for i in range(len(indices_roi)):
            index = indices_roi[i]
            value = interpolated_roi[i, -1]
            roi[index[0], index[1], index[2]] = value
        return roi

    def __get_boxinfo(self, box_shape: Tuple[int, int, int], interpolation_method: str,
                      voxel_size: Tuple[float, float, float], axis: int) -> (Tuple[float, float, float],
                                                                             Tuple[float, float, float]):
        """
        get voxel size of roi volume for linear or no interpolation
        :param box_shape: shape of roi box
        :param interpolation_method: the interpolation method
        :param voxel_size: target voxel size of roi
        :param axis: where interpolation was applied to in case of linear interpolation
        :return: voxel size of roi volume
        """
        if interpolation_method == "trilinear" or interpolation_method == "nearest":
            return voxel_size
        elif interpolation_method == "linear":
            vs: List[float] = [self.__voxel_size[0], self.__voxel_size[1], self.__voxel_size[2]]
            vs[axis] = voxel_size[axis]
            voxel_size = (float(vs[0]), float(vs[1]), float(vs[2]))
        else:  # no interpolation
            voxel_size: Tuple[float, float, float] = (float(self.__voxel_size[0]), float(self.__voxel_size[1]),
                                                      float(self.__voxel_size[2]))
        return voxel_size

    def create_roi(self, box_shape: Tuple[int, int, int] = (64, 64, 64), interpolation_method: str = "linear",
                   voxel_size: Tuple[float, float, float] = (-1., -1., -1.),
                   offset: Tuple[int, int, int] = (0, 0, 0), axis: int = 2):
        """
        create left and right roi volumes from segmentations and original CT image
        :param box_shape: target shape of roi volume
        :param interpolation_method: the interpolation method ("trilinear", "nearest", "linear", "")
        :param voxel_size: target voxel size of roi - for linear or no interpolation, -1. can be set in dimensions
        where voxel size of CT image is used
        :param offset: offset to add in case of inaccurate segmentations, given in number of voxels
        :param axis: where linear interpolation should be applied to
        """
        roi_box: np.ndarray = np.zeros(box_shape)
        indices_left, shifted_roi_l = self.__shift(roi_box.copy(), side="left")
        indices_right, shifted_roi_r = self.__shift(roi_box.copy(), side="right")
        shifted_roi_l = self.__add_offset(shifted_roi_l, offset, interpolation_method, "left", axis)
        shifted_roi_r = self.__add_offset(shifted_roi_r, offset, interpolation_method, "right", axis)
        interpolated_left = self.__interpolate(shifted_roi_l, interpolation_method, "left", voxel_size, axis)
        interpolated_right = self.__interpolate(shifted_roi_r, interpolation_method, "right", voxel_size, axis)
        roi_left = self.__map_interpolation_to_roi(interpolated_left, indices_left, roi_box.copy())
        roi_right = self.__map_interpolation_to_roi(interpolated_right, indices_right, roi_box.copy())
        voxel_size = self.__get_boxinfo(box_shape, interpolation_method, voxel_size, axis)
        self.__left_roi.set_roi(roi_left, voxel_size)
        self.__right_roi.set_roi(roi_right, voxel_size)

    def get_left_roi(self) -> ROI:
        return self.__left_roi

    def get_right_roi(self) -> ROI:
        return self.__right_roi

from typing import Tuple, List
import numpy as np
import linecache


class ROI:
    """
    class for storing clavicle ROIs
    """
    __side: str
    __data: np.ndarray
    __box_size: Tuple[float, float, float]
    __voxel_size: Tuple[float, float, float]

    def __init__(self, side: str = "left", path: str = ""):
        """
        :param side: clavicle side (left or right)
        :param path: path from where to load ROI data
        """
        if (side != "left") and (side != "right"):
            raise ValueError("side must be 'left' or 'right'")
        self.__side = side
        self.__data = np.zeros((0, 0, 0))
        self.__box_size = (0., 0., 0.)
        self.__voxel_size = (0., 0., 0.)
        if path:
            self.__read_roi(path)

    def __read_roi(self, path: str):
        """
        read ROI from a file
        :param path: path to file of ROI
        """
        data: np.ndarray = np.loadtxt(path)
        data_shape: str = linecache.getline(path, 1)[16:-2]
        box_size: str = linecache.getline(path, 2)[13:-2]
        vsize: str = linecache.getline(path, 3)[15:-2]
        data_shapes: List[str] = data_shape.replace(" ", "").split(",")
        box_sizes: List[str] = box_size.replace(" ", "").split(",")
        voxel_size: List[str] = vsize.replace(" ", "").split(",")
        shape: Tuple[int, int, int] = (int(data_shapes[0]), int(data_shapes[1]), int(data_shapes[2]))
        self.__data = data.reshape(shape)
        self.__box_size = (float(box_sizes[0]), float(box_sizes[1]), float(box_sizes[2]))
        self.__voxel_size = (float(voxel_size[0]), float(voxel_size[1]), float(voxel_size[2]))
        self.__side = linecache.getline(path, 4)[8:-1]

    def set_roi(self, data: np.ndarray, voxel_size: Tuple[float, float, float]):
        """
        set ROI parameters
        :param data: array of ROI
        :param box_size: size of roi box in mm * mm * mm
        :param voxel_size: voxel size of roi box in mm * mm * mm
        """
        self.__data = data
        self.__box_size = (float(data.shape[0]*voxel_size[0]), float(data.shape[1]*voxel_size[1]), float(data.shape[2]*voxel_size[2]))
        self.__voxel_size = (float(voxel_size[0]), float(voxel_size[1]), float(voxel_size[2]))

    def save_roi(self, path: str):
        """
        save ROI to given path
        :param path: path to file to save ROI to
        """
        with open(path, "w") as file:
            file.write("# Array shape: {0}\n".format(self.__data.shape))
            file.write("# Box size: {0}\n".format(self.__box_size))
            file.write("# Voxel Size: {0}\n".format(self.__voxel_size))
            file.write("# Side: " + self.__side + "\n")

            for slice in self.__data:
                file.write("# Slice\n")
                np.savetxt(file, slice, fmt="%.15f")
        print("ROI was saved to {0}".format(path))

    def get_roi(self) -> np.ndarray:
        """
        getter for array of roi volume
        :return: roi volume as array
        """
        return self.__data

    def get_box_size(self) -> Tuple[float, float, float]:
        """
        getter for box size
        :return: box size in mm * mm * mm
        """
        return self.__box_size

    def get_voxel_size(self) -> Tuple[float, float, float]:
        """
        getter for voxel size
        :return: voxel size in mm * mm * mm
        """
        return self.__voxel_size

    def get_side(self) -> str:
        return self.__side

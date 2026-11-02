import SimpleITK as sitk
import numpy as np
import random
import timeit
import os

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from tqdm import tqdm
from collections import defaultdict
from scipy.ndimage import generic_filter


def fill_missing(image, mask_missing, image_nobone):
    """
    使用去骨图像（非背景值）来填补原图中骨骼去除后的区域。

    Parameters:
    - image: 原始图像（如 combined_img）
    - mask_missing: 布尔掩膜，True 表示骨骼被移除的区域
    - image_nobone: 去除骨骼后的图像（不能直接用原图填）

    Returns:
    - filled_img: 填补后的图像
    """

    def replace_zero_filter(values):
        center = values[len(values) // 2]
        if center > 0:
            return center
        else:
            neighbors = [v for v in values if v > 0]
            return np.mean(neighbors) if neighbors else 0

    # 对 image_nobone 应用滤波，仅用于被 mask_missing 掩盖的区域
    filtered_nobone = generic_filter(image_nobone, replace_zero_filter, size=3, mode='nearest')

    # 用 filtered_nobone 中的值填充 image 中 mask_missing 为 True 的区域
    filled_img = np.where(mask_missing, filtered_nobone, image)

    return filled_img


def dilate_then_erode(image: sitk.Image, d_radius: int = 1, e_radius: int = 1, kernel_type: str = "ball") -> sitk.Image:
    """
    对输入图像先执行膨胀操作，再执行腐蚀操作，相当于闭运算（Closing）。

    参数：
        image (sitk.Image): 输入的二值图像（0/1或0/255）。
        d_radius (int): 膨胀的结构元半径。
        e_radius (int): 腐蚀的结构元半径。
        kernel_type (str): 结构元类型，可选："ball", "box", "cross"。

    返回：
        sitk.Image: 处理后的图像。
    """
    # 选择结构元素
    kernel_map = {
        "ball": sitk.sitkBall,
        "box": sitk.sitkBox,
        "cross": sitk.sitkCross
    }
    kernel = kernel_map.get(kernel_type.lower(), sitk.sitkBall)

    if isinstance(d_radius, int):
        d_radius = [d_radius] * image.GetDimension()
    if isinstance(e_radius, int):
        e_radius = [e_radius] * image.GetDimension()

    # 膨胀
    dilated = sitk.BinaryDilate(image, d_radius, kernel)

    # 腐蚀
    eroded = sitk.BinaryErode(dilated, e_radius, kernel)

    return eroded


def extract_mask_region_sitk(image_sitk, mask_sitk, mask_val, background_val=0):
    """
    提取mask_sitk中值为mask_val的区域，对应的image_sitk区域保留，其余设为background_val。

    Args:
        image_sitk (sitk.Image): 原始图像。
        mask_sitk (sitk.Image): 掩膜图像，整型。
        mask_val (int): 需要提取的mask值。
        background_val (int/float): 背景值，默认0。

    Returns:
        sitk.Image: 提取后的图像。
    """
    # 创建一个与mask同shape的二值掩膜（只保留mask_val的位置）
    binary_mask = sitk.Equal(mask_sitk, mask_val)

    # 使用掩膜乘原图像，只保留对应区域，其余为0
    masked_image = sitk.Mask(image_sitk, binary_mask, outsideValue=background_val)
    return masked_image


def folders_in(path_to_parent):
    for fname in os.listdir(path_to_parent):
        if os.path.isdir(os.path.join(path_to_parent, fname)):
            yield os.path.join(path_to_parent, fname)


def IterateFolder(folder):
    paths = os.walk(folder)

    path_list = []
    for path, dir_lst, file_lst in paths:
        for dir_name in dir_lst:
            full_path = os.path.join(path, dir_name)
            if len(list(folders_in(full_path))) == 0:
                path_list.append(full_path)
            else:
                pass
    return path_list


def IterateFile(folder):
    paths = os.walk(folder)

    path_list = []
    for path, dir_lst, file_lst in paths:
        for file_name in file_lst:
            full_path = os.path.join(path, file_name)
            path_list.append(full_path)
    return path_list


def RenameFilesinFolder(folder, new_name):
    file_list = IterateFile(folder)
    i = 1
    for file_path in file_list:
        new_path = os.path.join(folder, new_name.format(i))
        os.rename(file_path, new_path)
        i += 1
    return


def CheckFolderExist(f, new=True):
    if os.path.exists(f):
        return True
    else:
        if new:
            os.mkdir(f)
        return False


def visualize_quiver_field(displacement_field, step=10):
    # Downsample the field for easier visualization
    Z, Y, X = np.mgrid[0:displacement_field.shape[0]:step,
              0:displacement_field.shape[1]:step,
              0:displacement_field.shape[2]:step]

    U = displacement_field[::step, ::step, ::step, 0]  # X component
    V = displacement_field[::step, ::step, ::step, 1]  # Y component
    W = displacement_field[::step, ::step, ::step, 2]  # Z component

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.quiver(X, Y, Z, U, V, W, length=0.5, normalize=True)

    ax.set_title("3D Distortion Field Visualization")
    ax.set_xlabel("X-axis")
    ax.set_ylabel("Y-axis")
    ax.set_zlabel("Z-axis")
    plt.show()


def SaveNIIGZImage(img, p):
    sitk.WriteImage(img, p)
    return


def ConvertMasktoBinaryMask(mask):
    binary_mask = sitk.BinaryThreshold(mask, lowerThreshold=1, upperThreshold=255, insideValue=1, outsideValue=0)
    return binary_mask


def DilateorErodeMaskImage(mask, r, foreground=1):
    if r > 0:
        radius = [r, r, r]
        mask = sitk.BinaryDilate(mask, radius, sitk.sitkBall, foreground)
    elif r < 0:
        radius = [-r, -r, -r]
        mask = sitk.BinaryErode(mask, radius, sitk.sitkBall, foreground)
    return mask


def DilateMultiLabelMask(mask, r):
    radius = [r, r, r]
    # Create an empty image to store the dilated result
    dilated_mask = sitk.Image(mask.GetSize(), sitk.sitkUInt8)
    dilated_mask.CopyInformation(mask)

    # Iterate over each unique label in the mask
    unique_labels = sitk.GetArrayFromImage(mask)
    labels = set(unique_labels.flatten())  # Get unique labels in the mask

    for label in labels:
        if label != 0:  # Avoid dilating the background (label = 0)
            # Create a binary mask for this specific label
            binary_label_mask = sitk.BinaryThreshold(mask, lowerThreshold=float(label), upperThreshold=float(label),
                                                     insideValue=1, outsideValue=0)

            # Dilate the binary mask of the current label
            dilated_label_mask = sitk.BinaryDilate(binary_label_mask, radius, sitk.sitkBall)

            # Add the dilated label mask to the final result
            dilated_mask = sitk.Add(dilated_mask, dilated_label_mask * label)
            dilated_mask = sitk.Threshold(dilated_mask, lower=0, upper=float(label), outsideValue=float(label))

    return dilated_mask


def GenerateDistanceMap(mask, normalization=True):
    # SaveNIIGZImage(mask, "D:/Data/test/LoadedMask.nii.gz")
    mask = ConvertMasktoBinaryMask(mask)
    # SaveNIIGZImage(mask, "D:/Data/test/BinaryMask.nii.gz")
    mask_array = sitk.GetArrayFromImage(mask)
    inverted_mask = sitk.BinaryNot(mask)
    # SaveNIIGZImage(inverted_mask, "D:/Data/test/InvertedMask.nii.gz")
    distance_map = sitk.SignedMaurerDistanceMap(inverted_mask, insideIsPositive=False, squaredDistance=False,
                                                useImageSpacing=True)
    # SaveNIIGZImage(distance_map, "D:/Data/test/DistanceMap.nii.gz")
    distance_map_array = sitk.GetArrayFromImage(distance_map)

    bone_distance = np.where(mask_array == 1, distance_map_array, 0)

    # bone_distance_map = sitk.GetImageFromArray(bone_distance)
    # SaveNIIGZImage(bone_distance_map, "D:/Data/test/BoneDistanceMap.nii.gz")
    return bone_distance


def NormalizeBoneAreainCTImage(img, mask):
    img_array = sitk.GetArrayFromImage(img)
    binary_mask = ConvertMasktoBinaryMask(mask)
    binary_mask_array = sitk.GetArrayFromImage(binary_mask)

    bone_area = sitk.Mask(img, binary_mask)
    bone_area_array = sitk.GetArrayFromImage(bone_area)

    bone_area_pixels = img_array[binary_mask_array == 1]
    bone_area_pixels = bone_area_pixels[bone_area_pixels != 0]

    max_v = np.max(bone_area_pixels)
    min_v = np.min(bone_area_pixels)

    normalized_img_array = (bone_area_array - min_v) / (max_v - min_v)
    # normalized_img = sitk.GetImageFromArray(normalized_img_array)
    # SaveNIIGZImage(normalized_img, "D:/Data/test/normalized_img.nii.gz")

    return normalized_img_array


def GenerateRandomnessParameter(tau=0.5):
    yita = random.uniform(tau, 1)
    return yita


def GenerateBDRDMap(img_p, mask_p, dilate_msk=True):
    """
    followed by Paper, distance to bone surface, bone density and randomness are taken into consideration
    :param dilate_msk:
    :param img_p:
    :param mask_p:
    :return:
    """
    img = sitk.ReadImage(img_p)
    msk = sitk.ReadImage(mask_p)
    if dilate_msk:
        msk = DilateorErodeMaskImage(msk, 4)
    distance_map = GenerateDistanceMap(msk)
    bone_density_map = NormalizeBoneAreainCTImage(img, msk)
    randomness = GenerateRandomnessParameter()
    BDRD_map = distance_map * (bone_density_map * (1 - randomness) + randomness)
    # SaveNIIGZImage(sitk.GetImageFromArray(BDRD_map), "D:/Data/test/bdrd.nii.gz")

    return BDRD_map


def WatershedSegmentation(img, lev=1.5):
    img_array = sitk.GetArrayFromImage(img)
    neg_img_array = -1 * img_array
    neg_img = sitk.GetImageFromArray(neg_img_array)

    watershed = sitk.MorphologicalWatershed(neg_img, level=lev)
    # SaveNIIGZImage(watershed, "D:/Data/test/watershed.nii.gz")

    segmented_bone = sitk.Mask(watershed, sitk.Cast(img > 0, sitk.sitkUInt8))
    SaveNIIGZImage(segmented_bone, "D:/Data/test/segmented_bone.nii.gz")

    return segmented_bone


def FindLabels(mask):
    mask_array = sitk.GetArrayFromImage(mask)
    labels = np.unique(mask_array)
    labels = labels[labels > 0]
    return labels


def MaskImageArea(img, msk, background=-2048):
    img_array = sitk.GetArrayFromImage(img)
    msk_array = sitk.GetArrayFromImage(msk)
    mask_img_array = np.where(msk_array == 1, img_array, background)
    return sitk.GetImageFromArray(mask_img_array)


def DisplaceFragments(mask, max_translation=(4, 4, 4), max_rotation=(0.7, 0.7, 0.7), max_area=50000):
    mask_array = sitk.GetArrayFromImage(mask)
    labels = np.unique(mask_array)
    labels = labels[labels > 0]
    displaced_mask = sitk.Image(mask.GetSize(), sitk.sitkUInt8)
    displaced_mask.CopyInformation(mask)
    for label in labels:
        region_mask = mask_array == label
        region_image = sitk.GetImageFromArray(region_mask.astype(np.uint8))
        region_image.CopyInformation(mask)

        region_area = np.sum(region_mask)
        scale_factor = min(1.0, max_area / region_area)

        adjusted_translation = [t * scale_factor for t in max_translation]
        adjusted_rotation = [r * scale_factor for r in max_rotation]

        translation = [
            np.random.uniform(-adjusted_translation[i], adjusted_translation[i])
            for i in range(3)
        ]
        rotation = [
            np.radians(np.random.uniform(-adjusted_rotation[i], adjusted_rotation[i]))
            for i in range(3)
        ]

        transform = sitk.Euler3DTransform()
        transform.SetTranslation(translation)
        transform.SetRotation(rotation[0], rotation[1], rotation[2])

        displaced_region = sitk.Resample(region_image, mask, transform, sitk.sitkNearestNeighbor, 0)

        displaced_mask = sitk.Add(displaced_mask, displaced_region * label)
        displaced_mask = sitk.Threshold(displaced_mask, lower=0, upper=float(label), outsideValue=float(label))

    # SaveNIIGZImage(displaced_mask, "D:/Data/test/displaced_mask.nii.gz")
    return displaced_mask


def RandomTransform(max_translation, max_rotation):
    translation = [
        np.random.uniform(-max_translation[i], max_translation[i])
        for i in range(3)
    ]
    rotation_angles = [
        np.radians(np.random.uniform(-max_rotation[i], max_rotation[i]))
        for i in range(3)
    ]

    # Rotation matrix around X axis
    Rx = np.array([[1, 0, 0],
                   [0, np.cos(rotation_angles[0]), -np.sin(rotation_angles[0])],
                   [0, np.sin(rotation_angles[0]), np.cos(rotation_angles[0])]])

    # Rotation matrix around Y axis
    Ry = np.array([[np.cos(rotation_angles[1]), 0, np.sin(rotation_angles[1])],
                   [0, 1, 0],
                   [-np.sin(rotation_angles[1]), 0, np.cos(rotation_angles[1])]])

    # Rotation matrix around Z axis
    Rz = np.array([[np.cos(rotation_angles[2]), -np.sin(rotation_angles[2]), 0],
                   [np.sin(rotation_angles[2]), np.cos(rotation_angles[2]), 0],
                   [0, 0, 1]])

    # Combined rotation (first around Z, then Y, then X)
    rotation_matrix = np.dot(Rz, np.dot(Ry, Rx))
    return translation, rotation_matrix


def TransformCovertion(translation, rotation_angles):
    # Rotation matrix around X axis
    Rx = np.array([[1, 0, 0],
                   [0, np.cos(rotation_angles[0]), -np.sin(rotation_angles[0])],
                   [0, np.sin(rotation_angles[0]), np.cos(rotation_angles[0])]])

    # Rotation matrix around Y axis
    Ry = np.array([[np.cos(rotation_angles[1]), 0, np.sin(rotation_angles[1])],
                   [0, 1, 0],
                   [-np.sin(rotation_angles[1]), 0, np.cos(rotation_angles[1])]])

    # Rotation matrix around Z axis
    Rz = np.array([[np.cos(rotation_angles[2]), -np.sin(rotation_angles[2]), 0],
                   [np.sin(rotation_angles[2]), np.cos(rotation_angles[2]), 0],
                   [0, 0, 1]])

    # Combined rotation (first around Z, then Y, then X)
    rotation_matrix = np.dot(Rz, np.dot(Ry, Rx))
    return translation, rotation_matrix


def DisplaceFragmentsinImage(mask, image, translation=(4, 4, 4), rotation=(0.7, 0.7, 0.7), max_area=50000):
    mask_array = sitk.GetArrayFromImage(mask)
    image_array = sitk.GetArrayFromImage(image)
    labels = np.unique(mask_array)
    labels = labels[labels > 0]

    size = image.GetSize()

    # 初始化变换后图像和 label 归属图
    all_transformed = np.zeros((size[2], size[1], size[0]), dtype=np.float32)
    label_map = np.zeros_like(all_transformed, dtype=np.uint16)

    for label in labels:
        region_mask = mask_array == label
        region_area = np.sum(region_mask)
        if region_area == 0:
            continue

        scale_factor = min(1.0, max_area / region_area)
        adjusted_translation = [t * scale_factor for t in translation]
        adjusted_rotation = [r * scale_factor for r in rotation]
        # translation, rotation_matrix = TransformCovertion(adjusted_translation, adjusted_rotation)
        translation, rotation_matrix = RandomTransform(adjusted_translation, adjusted_rotation)

        # 裁剪图像 & mask 区域
        coords = np.argwhere(region_mask)
        min_coord = coords.min(axis=0)
        max_coord = coords.max(axis=0) + 1

        # img_crop = image_array[min_coord[0]:max_coord[0], min_coord[1]:max_coord[1], min_coord[2]:max_coord[2]]
        # mask_crop = region_mask[min_coord[0]:max_coord[0], min_coord[1]:max_coord[1], min_coord[2]:max_coord[2]]

        region_data = image_array * region_mask

        region_img = sitk.GetImageFromArray(region_data.astype(np.float32))
        region_img.CopyInformation(image)

        # 使用 SimpleITK Resample 实现刚体变换
        resampler = sitk.ResampleImageFilter()
        resampler.SetSize(region_img.GetSize())
        resampler.SetOutputSpacing(region_img.GetSpacing())
        resampler.SetOutputOrigin(region_img.GetOrigin())
        resampler.SetOutputDirection(region_img.GetDirection())

        transform = sitk.AffineTransform(3)
        transform.SetMatrix(rotation_matrix[:3, :3].flatten())
        transform.SetTranslation(translation)
        resampler.SetTransform(transform)
        resampler.SetDefaultPixelValue(0)

        transformed_img = resampler.Execute(region_img)
        transformed_array = sitk.GetArrayFromImage(transformed_img)

        # 插入变换结果，只填到还没写入的位置
        insert_mask = (transformed_array != 0) & (label_map == 0)
        all_transformed[insert_mask] = transformed_array[insert_mask]
        label_map[insert_mask] = label

    result_img = sitk.GetImageFromArray(all_transformed)
    result_img.CopyInformation(image)

    return result_img


def DisplaceFragmentsinMask(mask, image, translation=(4, 4, 4), rotation=(0.7, 0.7, 0.7), max_area=50000):
    mask_array = sitk.GetArrayFromImage(mask)
    labels = np.unique(mask_array)
    labels = labels[labels > 0]

    # Get the size and spacing of the image
    size = image.GetSize()

    # 用来保存变换后的所有区域
    all_transformed = np.zeros((size[2], size[1], size[0]), dtype=np.float32)

    for label in labels:
        region_mask = mask_array == label
        region_area = np.sum(region_mask)
        scale_factor = min(1.0, max_area / region_area)

        adjusted_translation = [t * scale_factor for t in translation]
        adjusted_rotation = [r * scale_factor for r in rotation]
        # translation, rotation_matrix = TransformCovertion(adjusted_translation, adjusted_rotation)
        translation, rotation_matrix = RandomTransform(adjusted_translation, adjusted_rotation)

        int_array = region_mask.astype(np.uint8)
        region_img = sitk.GetImageFromArray(int_array)
        # 使用SimpleITK的Resample方法进行变换
        resampler = sitk.ResampleImageFilter()
        resampler.SetSize(region_img.GetSize())
        resampler.SetOutputSpacing(region_img.GetSpacing())
        resampler.SetOutputOrigin(region_img.GetOrigin())
        resampler.SetOutputDirection(region_img.GetDirection())

        # 设置仿射变换矩阵
        transform = sitk.AffineTransform(3)
        transform.SetMatrix(rotation_matrix[:3, :3].flatten())  # 旋转矩阵
        transform.SetTranslation(translation)  # 平移向量

        resampler.SetTransform(transform)  # 应用变换

        # 执行重采样并返回结果
        transformed_img = resampler.Execute(region_img)
        transformed = sitk.GetArrayFromImage(transformed_img)

        # 将非零区域设为该 label 值（保持 label 编码）
        transformed[transformed > 0] = label

        # 更新 all_transformed：确保每个变换后的区域与原图并集
        all_transformed = np.maximum(all_transformed, transformed)

    displaced_image = sitk.GetImageFromArray(all_transformed)
    displaced_image.CopyInformation(image)

    return displaced_image


def CalculateDistortionField(ori_msk, new_msk):
    ori_array = sitk.GetArrayFromImage(ori_msk)
    new_array = sitk.GetArrayFromImage(new_msk)

    shape = ori_array.shape
    distortion_field = np.zeros((*shape, 3), dtype=np.float32)

    labels = np.unique(ori_array)
    labels = labels[labels > 0]

    for label in labels:
        ori_coords = np.argwhere(ori_array == label)
        new_coords = np.argwhere(new_array == label)

        if len(ori_coords) == 0 or len(new_coords) == 0:
            continue

        for ori, new in zip(ori_coords, new_coords):
            displacement = new - ori
            distortion_field[tuple(ori)] = displacement

    # visualize_quiver_field(distortion_field)

    return distortion_field


def CalculateDistortionFieldwithRegistration(fixed_image, moving_image):
    fixed_image = sitk.Cast(fixed_image, sitk.sitkFloat32)
    fixed_image = fixed_image / sitk.GetArrayViewFromImage(fixed_image).max()
    moving_image = sitk.Cast(moving_image, sitk.sitkFloat32)
    moving_image = moving_image / sitk.GetArrayViewFromImage(moving_image).max()

    registration = sitk.ImageRegistrationMethod()
    registration.SetMetricAsMattesMutualInformation()
    registration.SetMetricSamplingPercentage(1)
    registration.SetInterpolator(sitk.sitkLinear)

    transform = sitk.BSplineTransformInitializer(fixed_image, [5, 5, 5])
    registration.SetInitialTransform(transform)

    registration.SetOptimizerAsGradientDescent(learningRate=1.0, numberOfIterations=200)

    final_transform = registration.Execute(fixed_image, moving_image)
    distortion_field = final_transform.GetDisplacementField()
    SaveNIIGZImage(distortion_field, "D:/Data/test/distortion_field.nii.gz")
    return distortion_field


def AddDistortionFieldtoImage(img, d_field):
    SaveNIIGZImage(img, "D:/Data/test/img.nii.gz")

    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(img)
    resampler.SetTransform(sitk.DisplacementFieldTransform(d_field))
    resampler.SetInterpolator(sitk.sitkLinear)

    aligned_image = resampler.Execute(img)

    SaveNIIGZImage(aligned_image, "D:/Data/test/aligned_image.nii.gz")

    return aligned_image


def FractureSimulationV1forSingleImage(img_p, mask_p, max_tran=(4, 4, 4), max_rot=(0.7, 0.7, 0.7), lev=1.5):
    BDRD = GenerateBDRDMap(img_p, mask_p, dilate_msk=False)
    segmented_BDRD = WatershedSegmentation(sitk.GetImageFromArray(BDRD), lev=lev)
    image = sitk.ReadImage(img_p)
    msk = sitk.ReadImage(mask_p)

    displaced_BDRD = DisplaceFragmentsinImage(segmented_BDRD, image, max_translation=max_tran, max_rotation=max_rot)
    displaced_msk = DisplaceFragmentsinMask(segmented_BDRD, msk, max_translation=max_tran, max_rotation=max_rot)

    return displaced_BDRD, displaced_msk


def FractureSimulationforAllImages(img_folder, msk_folder, save_folder, save_msk_f, max_tran, max_rot, lev):
    img_list = IterateFile(img_folder)
    msk_list = []
    CheckFolderExist(save_folder)
    CheckFolderExist(save_msk_f)

    img_list = tqdm(img_list)
    for img_path in img_list:
        name = img_path.split("/")[-1]
        msk_path = os.path.join(msk_folder, name)
        msk_list.append(msk_path)

        # Fracture Simulation
        res_img, res_msk = FractureSimulationV1forSingleImage(img_path, msk_path, max_tran, max_rot, lev)
        img_save_path = os.path.join(save_folder, name)
        msk_save_path = os.path.join(save_msk_f, name)
        sitk.WriteImage(res_img, img_save_path)
        sitk.WriteImage(res_msk, msk_save_path)
    return


def ori_msk(args):
    pass


def AllFractureSimulationforoneCase(img_path, msk_path, save_img_f, save_mask_f, max_tran_list, max_rot_list, lev):
    f_name = (img_path.split("/")[-1]).split(".")[0]

    BDRD = GenerateBDRDMap(img_path, msk_path, dilate_msk=False)
    segmented_BDRD = WatershedSegmentation(sitk.GetImageFromArray(BDRD), lev=lev)
    # segmented_BDRD = dilate_then_erode(ori_segmented_BDRD, d_radius=20, e_radius=1)
    image = sitk.ReadImage(img_path)
    # sitk.WriteImage(image, os.path.join(save_img_f, f_name + "_ori_img.nii.gz"))

    msk = sitk.ReadImage(msk_path)

    img_array = sitk.GetArrayFromImage(image)
    new_msk = dilate_then_erode(msk, d_radius=20, e_radius=1)
    msk_small_d = dilate_then_erode(msk, d_radius=10, e_radius=1)
    new_msk_array = sitk.GetArrayFromImage(new_msk)
    msk_small_d_array = sitk.GetArrayFromImage(msk_small_d)
    background_val = 0  # 或设为0

    # 原图中，把原来的骨骼区域变成背景
    img_removed_bone = img_array.copy()
    img_removed_bone_small = img_array.copy()
    img_removed_bone[new_msk_array > 0] = background_val
    img_removed_bone_small[msk_small_d_array > 0] = background_val
    #
    # sitk.WriteImage(sitk.GetImageFromArray(img_removed_bone_small), os.path.join(save_img_f, f_name + "_remove_bone.nii.gz"))

    for i in tqdm(range(len(max_tran_list))):
        # translation = [
        #     np.random.uniform(-max_tran_list[i][j], max_tran_list[i][j])
        #     for j in range(3)
        # ]
        # rotation_angles = [
        #     np.radians(np.random.uniform(-max_rot_list[i][j], max_rot_list[i][j]))
        #     for j in range(3)
        # ]

        displaced_BDRD = DisplaceFragmentsinImage(segmented_BDRD, image, translation=max_tran_list[i],
                                                  rotation=max_rot_list[i])
        sitk.WriteImage(displaced_BDRD, os.path.join(save_img_f, f_name + "_{:02d}.nii.gz".format(i)))

        displaced_array = sitk.GetArrayFromImage(displaced_BDRD)

        # 替换有碎骨的地方
        combined_img = img_removed_bone.copy()
        combined_img[displaced_array > 0] = displaced_array[displaced_array > 0]
        # sitk.WriteImage(sitk.GetImageFromArray(combined_img),
        #                 os.path.join(save_img_f, f_name + "_add.nii.gz"))

        # mask出碎骨未覆盖的骨骼区域
        missed_mask = (new_msk_array > 0) & (displaced_array == 0)

        # 填补
        # combined_img[missed_mask] = fill_missing(combined_img, missed_mask, img_removed_bone)[missed_mask]
        combined_img[missed_mask] = fill_missing(combined_img, missed_mask, img_removed_bone_small)[missed_mask]

        # 保存
        final_img = sitk.GetImageFromArray(combined_img)
        final_img.CopyInformation(image)  # 保留空间信息
        sitk.WriteImage(final_img, os.path.join(save_img_f, f_name + "_{:02d}_fillImage.nii.gz".format(i)))

        displaced_msk = DisplaceFragmentsinMask(segmented_BDRD, msk, translation=max_tran_list[i],
                                                rotation=max_rot_list[i])
        sitk.WriteImage(displaced_msk, os.path.join(save_mask_f, f_name + "_{:02d}.nii.gz".format(i)))

        # displaced_ori_msk = DisplaceFragmentsinMask(ori_segmented_BDRD, ori_msk, translation=translation,
        #                                             rotation=rotation_angles)
        # # 存一些碎片
        # for v in [17, 18, 19]:
        #     label_img = extract_mask_region_sitk(displaced_BDRD, displaced_ori_msk, mask_val=v, background_val=-2048)
        #     sitk.WriteImage(label_img, os.path.join(save_img_f, f_name + "_{:02d}_label{:02d}.nii.gz".format(i, v)))

    return


if __name__ == "__main__":
    start = timeit.default_timer()

    image_folder = "../Test/FractureReduction/Sim/img/"
    mask_folder = "../Test/FractureReduction/Sim/msk/"
    save_folder = "../Test/FractureReduction/Sim/sim_img/"
    save_msk_folder = "../Test/FractureReduction/Sim/sim_msk/"

    level = 1.5
    max_t_list = [
        (0, 0, 0),  # GT
        # (8, 8, 8),  # origin
        # (0.003, 0.003, 0.003),  # ours
        # (3, 3, 2),  # SRN
        # (4, 4, 4),  # MBR
        # (4, 4, 4),  # CAS-Assembly
        # (3, 3, 3),  # GN-SPAK
        # (3, 5, 3),  # 3D-UNet
        # (4, 4, 3),  # SWIN-UNETR
        # (6, 5, 6),  # SSM-VPR
        # (3, 3, 3)   # 3StageFR
    ]
    max_r_list = [
        (0, 0, 0),  # GT
        # (2, 2, 2),  # origin
        # (0.003, 0.003, 0.003),  # ours
        # (0.8, 0.8, 0.8),  # SRN
        # (1.2, 1.2, 1.2),  # MBR
        # (2, 2.5, 2),  # CAS-Assembly
        # (1.5, 1.5, 1.5),  # GN-SPAK
        # (1.3, 1.3, 1.6),  # 3D-UNet
        # (1.2, 1.2, 1.2),  # SWIN-UNETR
        # (1.8, 1.8, 1.8),  # SSM-VPR
        # (1.0, 1.0, 1.0)  # 3StageFR
    ]

    # FractureSimulationforAllImages(img_folder=image_folder, msk_folder=mask_folder,
    #                                save_folder=save_folder, save_msk_f=save_msk_folder,
    #                                max_tran=max_t, max_rot=max_r, lev=level)

    file_name = "img2.nii.gz"

    # for file_name in ["img1.nii.gz", "img2.nii.gz", "img3.nii.gz"]:
    for file_name in ["HipCT022.nii.gz", "HipCT023.nii.gz", "HipCT028.nii.gz", "HipCT030.nii.gz", "HipCT032.nii.gz"]:
        if file_name == "img1.nii.gz":
            level = 2
        else:
            level = 1.5
        AllFractureSimulationforoneCase(
            img_path=image_folder + file_name,
            msk_path=mask_folder + file_name,
            save_img_f=save_folder, save_mask_f=save_msk_folder,
            max_tran_list=max_t_list, max_rot_list=max_r_list,
            lev=level
        )

    end = timeit.default_timer()
    print("total time: ", end - start)

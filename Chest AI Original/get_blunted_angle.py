import os
import numpy as np 
import cv2 
import pandas as pd

df = []

# for i in os.listdir('blunted_cp_pngs/'):
def get_angle(i):
    try:
        img = cv2.imread('blunted_cp_pngs/'+i)
        left_lung = ((img[..., 1] > 128) * 200).astype('uint8')
        right_lung = ((img[..., 0] > 128) * 200).astype('uint8')

        # get the cp angle of the left lung
        # first get the boundary of the left lung
        left_lung_boundary = cv2.Canny(left_lung.astype(np.uint8), 100, 220)
        # get the bottom-right most point of the left lung
        bottom_right = np.where(left_lung_boundary == 255)
        bottom_right = (bottom_right[0].max(), bottom_right[1].max())
        # get closes point on the boundary to the bottom-right most point
        left_lung_boundary_points = np.where(left_lung_boundary == 255)
        left_lung_boundary_points = np.array([left_lung_boundary_points[0], left_lung_boundary_points[1]]).T
        distances = np.linalg.norm(left_lung_boundary_points - np.array(bottom_right), axis=1)
        closest_point = left_lung_boundary_points[distances.argmin()]
        bottom_right = closest_point
        
        # get mid-points of the left lung
        mid_points = np.where(left_lung == 200)
        mid_points = (int(mid_points[0].mean()), int(mid_points[1].mean()))

        point_a = (mid_points[0], np.nonzero(left_lung[mid_points[0], :])[0].max())
        point_b = (np.nonzero(left_lung[:, mid_points[1]])[0].max(), mid_points[1])

        left_lung_boundary = cv2.cvtColor(left_lung_boundary, cv2.COLOR_GRAY2BGR)
        cv2.line(left_lung_boundary, (int(bottom_right[1]), int(bottom_right[0])), (int(point_b[1]), int(point_b[0])), (0, 0, 255), 2)
        cv2.line(left_lung_boundary, (int(bottom_right[1]), int(bottom_right[0])), (int(point_a[1]), int(point_a[0])), (0, 0, 255), 2)

        # first get the boundary of the right lung
        right_lung_boundary = cv2.Canny(right_lung.astype(np.uint8), 100, 220)
        # get the bottom-left most point of the right lung
        bottom_left = np.where(right_lung_boundary == 255)
        bottom_left = (bottom_left[0].max(), bottom_left[1].min())
        # get closes point on the boundary to the bottom-left most point
        right_lung_boundary_points = np.where(right_lung_boundary == 255)
        right_lung_boundary_points = np.array([right_lung_boundary_points[0], right_lung_boundary_points[1]]).T
        distances = np.linalg.norm(right_lung_boundary_points - np.array(bottom_left), axis=1)
        closest_point = right_lung_boundary_points[distances.argmin()]
        bottom_left = closest_point

        # get mid-points of the right lung
        mid_points = np.where(right_lung == 200)
        mid_points = (int(mid_points[0].mean()), int(mid_points[1].mean()))

        point_c = (mid_points[0], np.nonzero(right_lung[mid_points[0], :])[0].min())
        point_d = (np.nonzero(right_lung[:, mid_points[1]])[0].max(), mid_points[1])

        right_lung_boundary = cv2.cvtColor(right_lung_boundary, cv2.COLOR_GRAY2BGR)
        cv2.line(right_lung_boundary, (int(bottom_left[1]), int(bottom_left[0])), (int(point_c[1]), int(point_c[0])), (0, 0, 255), 2)
        cv2.line(right_lung_boundary, (int(bottom_left[1]), int(bottom_left[0])), (int(point_d[1]), int(point_d[0])), (0, 0, 255), 2)

        # save the boundary
        cv2.imwrite('blunted_cp_angles/' + i.replace('_chest_mask', '_right_lung_boundary'), right_lung_boundary)

        # save the boundary
        cv2.imwrite('blunted_cp_angles/' + i.replace('_chest_mask', '_left_lung_boundary'), left_lung_boundary)

        # get the angles
        a_br = np.array(point_a) - np.array(bottom_right)
        b_br = np.array(point_b) - np.array(bottom_right)
        angle_ab = np.arccos(np.dot(a_br, b_br) / (np.linalg.norm(a_br) * np.linalg.norm(b_br))) * 180 / np.pi

        c_bl = np.array(point_c) - np.array(bottom_left)
        d_bl = np.array(point_d) - np.array(bottom_left)
        angle_cd = np.arccos(np.dot(c_bl, d_bl) / (np.linalg.norm(c_bl) * np.linalg.norm(d_bl))) * 180 / np.pi

        # df.append([i, angle_ab, angle_cd])
        return [i, angle_ab, angle_cd]
    except Exception as e:
        print(i, e)
        return [i, -1, -1]

a = os.listdir('blunted_cp_pngs/')
a = [i for i in a if '_chest_mask' in i]
a = sorted(a)
a = a[:50]

import concurrent.futures
with concurrent.futures.ProcessPoolExecutor() as executor:
    results = executor.map(get_angle, a)
    for result in results:
        df.append(result)

df = pd.DataFrame(df, columns=['filename', 'left_lung_angle', 'right_lung_angle'])

df.to_csv('blunted_cp_angles.csv', index=False)
from datetime import datetime
import os
import sys
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QVBoxLayout, QHBoxLayout, QPushButton, 
    QLabel, QFileDialog, QWidget, QMessageBox, QScrollArea, QSpacerItem, QSizePolicy
)
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import Qt
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops


def show_image(image, name = "Image", scale = 1.0):
    fx = 0.05 / scale
    fy = 0.05 / scale
    resized = cv2.resize(image, None, fx = 0.2, fy = 0.2, interpolation=cv2.INTER_AREA)
    cv2.imshow(name, resized)

class MainWindow(QMainWindow):
    def __init__(self):
        super(MainWindow, self).__init__()
        self.setWindowTitle("病理切片图像处理工具")
        self.setFixedSize(1920, 1080)
        self.setGeometry(100, 100, 1920, 1080)

        # 主窗口布局
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.layout = QHBoxLayout()
        self.central_widget.setLayout(self.layout)

        # 按钮布局 (左侧)
        self.button_layout = QVBoxLayout()
        self.layout.addLayout(self.button_layout, stretch=1)

        # 显示区域布局 (右侧)
        self.image_area = QScrollArea()
        self.image_label = QLabel("请加载病理切片图像")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_area.setWidget(self.image_label)
        self.image_area.setWidgetResizable(True)
        self.layout.addWidget(self.image_area, stretch=4)

        # 为左侧按钮设置布局和样式
        self.create_button("加载图像", self.load_image)
        self.create_button("去除噪声", self.remove_noise)
        self.create_button("去除背景", self.remove_background)
        self.create_button("去除断片", self.remove_small_fragments)
        self.create_button("矫正色彩", self.correct_color)
        self.create_button("提取ROI区域", self.extract_roi)
        self.create_button("一次性处理", self.process_all)
        self.create_button("分割图像", self.mappping)
        self.create_button("保存切片", self.save_image)
        self.create_button("识别汇管区", self.analyze_portal_areas)  # 新增按钮

        spacer_bottom = QSpacerItem(20, 20, QSizePolicy.Minimum, QSizePolicy.Expanding)
        self.button_layout.addSpacerItem(spacer_bottom)

        # 当前加载的图像
        self.origin_image = None
        self.color_corrected_image = None
        self.noise_removed_image = None
        self.background_removed_mask = None
        self.fragment_removed_image = None
        self.mapping_image = None
        self.roi_image = None
        self.slices_position = []
        self.roi_slices_position = []
        self.result_image = None

    def create_button(self, text, callback):
        button = QPushButton(text)
        button.setFixedSize(150, 50)
        button.clicked.connect(callback)
        self.button_layout.addWidget(button, alignment=Qt.AlignTop)

    def show_image_on_label(self, image):
        if image is not None:
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            height, width, channel = rgb_image.shape
            qimage = QImage(rgb_image.data, width, height, channel * width, QImage.Format_RGB888)
            pixmap = QPixmap.fromImage(qimage).scaled(self.image_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.image_label.setPixmap(pixmap)
        else:
            QMessageBox.warning(self, "错误", "未找到处理图像")

    def load_image(self):

        self.origin_image = None
        self.color_corrected_image = None
        self.noise_removed_image = None
        self.background_removed_mask = None
        self.fragment_removed_image = None
        self.mapping_image = None
        self.roi_image = None
        self.slices_position = []
        self.roi_slices_position = []
        self.result_image = None

        file_path, _ = QFileDialog.getOpenFileName(self, "选择图像", "", "Images (*.png *.jpg *.bmp *.tif *.tiff)")
        if file_path:
            self.origin_image =  cv2.imdecode(np.fromfile(file_path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if self.origin_image is None:
                QMessageBox.critical(self, "错误", "无法加载图像")
            else:
                self.show_image_on_label(self.origin_image)

    # 高斯滤波 中值滤波
    def remove_noise(self):
        if self.origin_image is None:
            QMessageBox.warning(self, "错误", "请先加载图像！")
            return

        if self.noise_removed_image is None:
            processing_image = self.origin_image.copy()

            lab = cv2.cvtColor(processing_image, cv2.COLOR_BGR2Lab)
            l, a, b = cv2.split(lab)
            # show_image(lab, "Lab通道")
            # show_image(l, "L通道")
            # show_image(a, "a通道")
            # show_image(b, "b通道")

            hsv = cv2.cvtColor(processing_image, cv2.COLOR_BGR2HSV)
            h, s, v = cv2.split(hsv)
            # show_image(hsv, "HSV通道")
            # show_image(h, "H通道")
            # show_image(s, "S通道")
            # show_image(v, "V通道")

            noise_removed = cv2.GaussianBlur(processing_image, (5, 5), 0)
            noise_removed = cv2.medianBlur(noise_removed, 5)

            self.noise_removed_image = noise_removed

        self.show_image_on_label(self.noise_removed_image)

    # 灰度化二值/hsv中的s二值 闭操作 开操作 floodFill填充掩码空隙
    def remove_background(self):
        if self.noise_removed_image is None:
            QMessageBox.warning(self, "错误", "请先去除噪声！")
            return

        if self.background_removed_mask is None:
            processing_image = self.noise_removed_image.copy()

            scale_factor = 0.25  # 金字塔缩放比例，可以根据性能需求调整
            small_processing_image = cv2.resize(processing_image, None, fx=scale_factor, fy=scale_factor, interpolation=cv2.INTER_AREA)

            gray = cv2.cvtColor(small_processing_image, cv2.COLOR_BGR2GRAY)
            _, gray_thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
            hsv = cv2.cvtColor(small_processing_image, cv2.COLOR_BGR2HSV)
            h, s, v = cv2.split(hsv)
            _, s_thresh = cv2.threshold(s, 15, 255, cv2.THRESH_BINARY)

            diff_gray = np.mean(gray[gray_thresh == 0]) - np.mean(gray[gray_thresh == 255])
            diff_s = np.mean(s[s_thresh == 0]) - np.mean(s[s_thresh == 255])
            thresh = gray_thresh if diff_gray > diff_s else s_thresh

            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
            thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
            thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

            fill = cv2.copyMakeBorder(thresh, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=(0, 0, 0))
            cv2.floodFill(fill, None, (0, 0), 255)
            small_mask = cv2.bitwise_or(thresh,cv2.bitwise_not(fill[1:-1, 1:-1]))

            large_mask = cv2.resize(small_mask, (processing_image.shape[1], processing_image.shape[0]), interpolation=cv2.INTER_LINEAR)

            self.background_removed_mask = large_mask

        self.show_image_on_label(self.background_removed_mask)

    # 连通域分析 记录面积大于100000的区域
    def remove_small_fragments(self):
        if self.background_removed_mask is None:
            QMessageBox.warning(self, "错误", "请先去除背景！")
            return
        
        if self.fragment_removed_image is None:
            background_mask = self.background_removed_mask.copy()
            noise_removed_img = self.noise_removed_image.copy()

            scale_factor = 0.25
            small_mask = cv2.resize(
                background_mask, 
                None, 
                fx=scale_factor, 
                fy=scale_factor, 
                interpolation=cv2.INTER_AREA
            )
            
            slice_area_min = 100000 * scale_factor * scale_factor  # 小块面积与比例调整
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(small_mask)
            small_fragment_removed_mask = np.zeros_like(small_mask)
            
            slices_position_scaled = []
            for i in range(1, num_labels):
                if stats[i, cv2.CC_STAT_AREA] > slice_area_min:
                    small_fragment_removed_mask[labels == i] = 255
                    x, y, w, h = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP], stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
                    slices_position_scaled.append((x, y, w, h))
            
            fragment_removed_mask = cv2.resize(
                small_fragment_removed_mask, 
                (background_mask.shape[1], background_mask.shape[0]), 
                interpolation=cv2.INTER_NEAREST # INTER_NEAREST 插值方式不会引入灰度值，可以保持掩码的二值特性。
            )
            for x, y, w, h in slices_position_scaled:
                self.slices_position.append((int(x / scale_factor), int(y / scale_factor), int(w / scale_factor), int(h / scale_factor)))
            
            fragment_removed = np.full_like(noise_removed_img, (0, 0, 0))
            cv2.copyTo(noise_removed_img, fragment_removed_mask, fragment_removed)
           
            self.fragment_removed_image = fragment_removed

        self.show_image_on_label(self.fragment_removed_image)

    def correct_color(self):
        if self.fragment_removed_image is None:
            QMessageBox.warning(self, "错误", "请先去除断片！")
            return

        if self.color_corrected_image is None:
            img = self.fragment_removed_image.copy()

            mask = cv2.inRange(img, (1, 1, 1), (255, 255, 255))
            hsv_img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
            h, s, v = cv2.split(hsv_img)
            avg_saturation = cv2.mean(s, mask=mask)[0]  # 平均饱和度
            avg_brightness = cv2.mean(v, mask=mask)[0]  # 平均亮度
            masked_v = v[mask > 0]
            v_min, v_max = np.min(masked_v), np.max(masked_v)

            if avg_saturation < 50:
                sat_coef = 1.8 - avg_saturation / 120.0
            elif avg_saturation < 100:
                sat_coef = 1.4 - avg_saturation / 300.0
            else:
                sat_coef = 1.0

            if avg_brightness < 80:
                bright_coef = 1.5 + (80 - avg_brightness) / 75.0  # 更高增益（非线性调节）
            elif avg_brightness < 150:
                bright_coef = 1.2 + (150 - avg_brightness) / 200.0
            elif avg_brightness > 200:
                bright_coef = 0.90 - (avg_brightness - 200) / 600.0  # 平滑减弱亮度提升
            else:
                bright_coef = 1.0

            s *= sat_coef  # 动态增强饱和度
            s = np.clip(s, 0, 255)  # 限制增强幅度
            v *= bright_coef  # 动态增强亮度
            v = np.clip(v, 0, 255)

            if v_max - v_min > 0:
                v = (v - v_min) / (v_max - v_min) * 255  # 拉伸对比度动态范围
            v = np.clip(v, 0, 255)  # 再次限制范围
            hsv_img = cv2.merge((h, s, v))

            corrected_img = cv2.cvtColor(hsv_img.astype(np.uint8), cv2.COLOR_HSV2BGR)

            self.color_corrected_image = corrected_img

        self.show_image_on_label(self.color_corrected_image)

    def extract_roi(self):
        if self.color_corrected_image is None:
            QMessageBox.warning(self, "错误", "请先矫正色彩失衡！")
            return

        if self.roi_image is None:
            color_corrected  = self.color_corrected_image.copy()
            processing_image = self.fragment_removed_image.copy()

            scale_factor = 0.25
            small_color = cv2.resize(
                color_corrected, None, 
                fx=scale_factor, fy=scale_factor, 
                interpolation=cv2.INTER_AREA
            )
            
            # hsv提取
            # small_hsv = cv2.cvtColor(small_color, cv2.COLOR_BGR2HSV)
            # small_h = small_hsv[:, :, 0]
            # lower_hue_blue = 100  # 蓝色下限（色调下限）
            # upper_hue_blue = 140 # 蓝色上限（色调上限）
            # small_blue_mask = cv2.inRange(small_h, lower_hue_blue, upper_hue_blue)

            # rgb提取
            small_b, small_g, small_r = cv2.split(small_color)
            blue_condition = (small_b > small_g) & (small_b > small_r)
            small_blue_mask = np.uint8(blue_condition) * 255

            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            small_blue_mask = cv2.morphologyEx(small_blue_mask, cv2.MORPH_CLOSE, kernel)
            small_blue_mask = cv2.morphologyEx(small_blue_mask, cv2.MORPH_OPEN, kernel)

            fill = cv2.copyMakeBorder(small_blue_mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=(0, 0, 0))
            cv2.floodFill(fill, None, (0, 0), 255)
            small_blue_mask = cv2.bitwise_or(small_blue_mask,cv2.bitwise_not(fill[1:-1, 1:-1]))

            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
            small_blue_mask = cv2.morphologyEx(small_blue_mask, cv2.MORPH_OPEN, kernel)
            small_blue_mask = cv2.morphologyEx(small_blue_mask, cv2.MORPH_CLOSE, kernel)

            slice_area_min = small_blue_mask.shape[1] * small_blue_mask.shape[0] * 0.00005  # 小块面积与比例调整
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(small_blue_mask)
            small_fragment_removed_blue_mask = np.zeros_like(small_blue_mask)

            slices_position_scaled = []
            for i in range(1, num_labels):
                if stats[i, cv2.CC_STAT_AREA] > slice_area_min:
                    small_fragment_removed_blue_mask[labels == i] = 255
                    x, y, w, h = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP], stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
                    slices_position_scaled.append((x, y, w, h))

            blue_mask = cv2.resize(
                small_fragment_removed_blue_mask, 
                (color_corrected.shape[1], color_corrected.shape[0]), 
                interpolation=cv2.INTER_NEAREST  # 使用最近邻避免插值模糊
            )
            
            for x, y, w, h in slices_position_scaled:
                self.roi_slices_position.append((int(x / scale_factor), int(y / scale_factor), int(w / scale_factor), int(h / scale_factor)))
            
            result = cv2.bitwise_and(processing_image, processing_image, mask=blue_mask)
            
            self.roi_image = result

        self.show_image_on_label(self.roi_image)

    # 去噪 去背景 去小断片 矫正色彩 提取ROI区域
    def process_all(self):
        if self.origin_image is None:
            QMessageBox.warning(self, "错误", "请先加载图像！")
            return

        self.remove_noise()
        self.remove_background()
        self.remove_small_fragments()
        self.correct_color()
        self.extract_roi()
        self.analyze_portal_areas()

    def mappping(self):
        if self.fragment_removed_image is None:
            QMessageBox.warning(self, "错误", "请先去除小断片！")
            return
        
        if self.mapping_image is None:
            processing_image = self.origin_image.copy()

            mapping = processing_image
            for i, (x, y, w, h) in enumerate(self.slices_position):
                cv2.rectangle(
                    mapping,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 0),
                    10
                )
                
                cv2.putText(
                    mapping,
                    f"#{i + 1}",
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    10,
                    (0, 255, 0),
                    10
                )

            self.mapping_image = mapping

        self.show_image_on_label(self.mapping_image)

    def save_image(self):
        if self.mapping_image is None:
            QMessageBox.warning(self, "错误", "请先分割图像！")
            return

        output_dir = QFileDialog.getExistingDirectory(self, "选择保存目录")
        if not output_dir:
            return
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        for i, (x, y, w, h) in enumerate(self.slices_position):
            slice_image = self.fragment_removed_image[y:y + h, x:x + w]
            slice_filename = f"slice_{i + 1}_x{x}_y{y}_{timestamp}.jpg"
            slice_path = os.path.join(output_dir, slice_filename)
            ret, buf = cv2.imencode('.jpg', slice_image)
            if ret:
                buf.tofile(slice_path)
        QMessageBox.information(self, "保存成功", f"切片已保存到: {output_dir}")

    def analyze_portal_areas(self):
        if self.roi_image is None:
            QMessageBox.warning(self, "错误", "请先提取ROI区域！")
            return
        
        if self.result_image is None:
            pyramid = [self.roi_image]
            # for _ in range(1):
            #     pyramid.append(cv2.pyrDown(pyramid[-1]))

            all_contours = []
            for scale, img in enumerate(pyramid):
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

                # edges = cv2.Canny(gray, 110, 120)
                v = np.median(gray)
                lower = int(max(0, (1.0 - 0.33) * v))
                upper = int(min(255, (1.0 + 0.33) * v))
                edges = cv2.Canny(gray, lower, upper)
                edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
                cv2.imwrite(f"edge_MORPH.png", edges)

                fill = cv2.copyMakeBorder(edges, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=(0, 0, 0))
                cv2.floodFill(fill, None, (0, 0), 255)
                edges = cv2.bitwise_not(fill[1:-1, 1:-1])
                edges = cv2.morphologyEx(edges, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                cv2.imwrite(f"edge_fill.png", edges)

                contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
                mask = np.zeros_like(edges)
                # 输出连通域数量
                print(f"Scale {scale}: Found {len(contours)} contours")
                for cnt in contours:
                    area = cv2.contourArea(cnt)
                    if area >= 500:
                        cv2.drawContours(mask, [cnt], -1, 255, -1)  # -1表示填充轮廓
                filtered_edges = cv2.bitwise_and(edges, mask)
                cv2.imwrite(f"filtered_edges.png", filtered_edges)

                scale_factor = 2 ** scale
                for cnt in contours:
                    cnt[:, :, :2] *= scale_factor
                all_contours.extend(contours)
            
            self.portal_areas = self._filter_contours(all_contours)
            self._generate_report()

        self.draw_contours_on_original()

    def _extract_features(self, contour):
        x, y, w, h = cv2.boundingRect(contour)
        roi_region = self.roi_image[y:y+h, x:x+w]
        
        # 纹理特征（GLCM多角度）
        gray = cv2.cvtColor(roi_region, cv2.COLOR_BGR2GRAY)
        glcm = graycomatrix(gray, distances=[1,3,5], angles=[0, np.pi/4], levels=256, symmetric=True)
        contrast = np.mean(graycoprops(glcm, 'contrast'))
        homogeneity = np.mean(graycoprops(glcm, 'homogeneity'))
        
        # 形状特征
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        circularity = (4 * np.pi * area) / (perimeter**2 + 1e-6)
        
        # 结构特征（凸包缺陷）
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        solidity = area / (hull_area + 1e-6)
        
        return {
            'contrast': contrast,
            'homogeneity': homogeneity,
            'circularity': circularity,
            'solidity': solidity,
            'area': area
        }

    def _filter_contours(self, contours):
        valid_contours = []
        filtered = [c for c in contours if 500 < cv2.contourArea(c)]
        for cnt in filtered:
            features = self._extract_features(cnt)
            
            is_portal = (
                (features['contrast'] > 50)
                and (features['homogeneity'] < 0.5) 
                and (0.15 < features['circularity'] < 0.9) 
                or 1
            )
            
            if is_portal:
                valid_contours.append({
                    "contour": cnt,
                    "features": features,
                })
        
        return self._apply_nms(valid_contours)
    
    def _apply_nms(self, contours):
        # 按面积排序并消除重叠
        contours.sort(key=lambda x: -x['features']['area'])
        keep = []
        mask = np.zeros_like(cv2.cvtColor(self.roi_image, cv2.COLOR_BGR2GRAY))
        
        for c in contours:
            cnt = c['contour']
            temp_mask = np.zeros_like(mask)
            cv2.drawContours(temp_mask, [cnt], -1, 255, -1)
            
            if cv2.bitwise_and(temp_mask, mask).sum() == 0:
                keep.append(c)
                cv2.bitwise_or(mask, temp_mask, mask)
        
        return keep
  
    def _generate_report(self):
        # 生成位置-面积映射表
        position_table = [
            # f"区域#{i+1}: 中心坐标({c['position'][0]},{c['position'][1]}), "
            f"面积={c['features']['area']}像素"
            for i, c in enumerate(self.portal_areas)
        ]
        
        report = [
            "病理切片汇管区检测报告",
            "============================",
            f"总检测区域数量: {len(self.portal_areas)}",
            *position_table,  # 插入详细位置信息
        ]
        
        # 保存报告文件
        with open("portal_area_report.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(report))

    def draw_contours_on_original(self):
        """在原图上用绿色边缘绘制检测结果"""
        if self.result_image is None:
            result_image = self.origin_image.copy()
            
            for area in self.portal_areas:
                # 统一使用绿色轮廓，线宽=5px
                cv2.drawContours(
                    result_image, 
                    [area["contour"]], 
                    -1, 
                    (0, 255, 0),  # BGR绿色
                    20
                )
            self.result_image = result_image
        self.show_image_on_label(self.result_image)
  
    
if __name__ == "__main__":
    app = QApplication(sys.argv)
    main_window = MainWindow()
    main_window.show()
    sys.exit(app.exec_())

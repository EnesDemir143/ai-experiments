import copy

import torch
import torch.nn as nn


class MeanTeacher(nn.Module):
    def __init__(self, student_model, alpha=0.999):
        super(MeanTeacher, self).__init__()
        self.alpha = alpha

        self.student = student_model
        self.teacher = copy.deepcopy(student_model)

        for param in self.teacher.parameters():
            param.requires_grad = False

    def update_ema(self, global_step):
        """
        Student ağırlıklarını Teacher'a EMA ile aktarır.
        Formül: Linear interpolation (lerp)
        t_p = t_p × α + s_p × (1 − α)
        """
        # Eğitim başında Teacher'ın hızlı ısınması için dinamik alpha
        actual_alpha = min(1 - 1 / (global_step + 1), self.alpha)

        with torch.no_grad():
            for t_p, s_p in zip(self.teacher.parameters(), self.student.parameters()):
                # start + weight × (end − start), Start = t_p, End = s_p, weight = (1 - actual_alpha)
                t_p.lerp_(s_p, 1 - actual_alpha)

    def forward_student(self, x):
        """Student modelinden tahmin al (Gradyan akışı açık)"""
        return self.student(x)

    def forward_teacher(self, x):
        """Teacher modelinden tahmin al (Gradyan akışı kapalı)"""
        with torch.no_grad():
            return self.teacher(x)

    def predict(self, x, use_teacher=True):
        """
        Test zamanı tahmin fonksiyonu.
        Genellikle SSL'de Teacher modeli daha stabil ve performanslıdır.
        """
        self.eval()
        with torch.no_grad():
            if use_teacher:
                return self.teacher(x)
            else:
                return self.student(x)

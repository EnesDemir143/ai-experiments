import torch
import torch.nn as nn
import torch.nn.functional as F


class SupervisedLoss(nn.Module):
    def __init__(self):
        super(SupervisedLoss, self).__init__()
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, logits, targets):
        # MedMNIST etiketlerini (N, 1) -> (N) haline getiriyoruz
        targets = targets.view(-1).long()
        return self.criterion(logits, targets)


class ConsistencyLoss(nn.Module):
    def __init__(self):
        super(ConsistencyLoss, self).__init__()

    def forward(self, student_logits, teacher_logits):
        # 1. Olasılıklara çevir
        student_probs = F.softmax(student_logits, dim=1)
        teacher_probs = F.softmax(teacher_logits, dim=1)

        # 2. Aralarındaki farkın karesini al (MSE)
        return F.mse_loss(student_probs, teacher_probs)


class DeBiasedClassificationLoss(nn.Module):
    def __init__(self, delta=0.05):
        super().__init__()
        self.delta = delta

    def forward(self, student_logits, teacher_logits):
        with torch.no_grad():
            teacher_probs = F.softmax(teacher_logits, dim=1)

            # Belirli bir eşiğin (delta) altındaki gürültülü sınıfları yerinde (in-place) sıfırla
            # Bu işlem saçılmış düşük değerli tahminlerin yarattığı gürültüyü temizler
            teacher_probs.masked_fill_(teacher_probs < self.delta, 0)

            # Bu, makalede belirtilen "compact soft labels" (kompakt yumuşak etiketler) yapısını oluşturur
            refined_probs = teacher_probs / (
                teacher_probs.sum(dim=1, keepdim=True) + 1e-8
            )

        # 2. Student tahmini (KL Divergence için Log-Softmax gereklidir)
        student_log_probs = F.log_softmax(student_logits, dim=1)

        # 3. Consistency Regularization: Student'ı rafine edilmiş dağılıma benzet
        loss = F.kl_div(student_log_probs, refined_probs, reduction="batchmean")

        return loss


class SSLLossCalculator:
    def __init__(self, device, mode="mean_teacher", delta=0.05):
        self.sup_crit = SupervisedLoss().to(device)
        self.mode = mode

        if mode == "mean_teacher":
            self.unsup_crit = ConsistencyLoss().to(device)
        elif mode == "debiased_teacher":
            self.unsup_crit = DeBiasedClassificationLoss(delta=delta).to(device)
        else:
            raise ValueError(
                "Geçersiz mod! 'mean_teacher' veya 'debiased_teacher' seçin."
            )

    def calculate(
        self, student_out_l, target_l, student_out_u, teacher_out_u, rampup_weight
    ):
        # 1. Labeled (Supervised) Loss
        loss_sup = self.sup_crit(student_out_l, target_l)

        # 2. Unlabeled (Consistency/De-biased) Loss
        loss_unsup = self.unsup_crit(student_out_u, teacher_out_u)

        # 3. Total Loss: L = Lsup + λLunsup
        total_loss = loss_sup + (rampup_weight * loss_unsup)

        return total_loss, loss_sup, loss_unsup

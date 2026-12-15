# 3D volume imputation implementation
import torch
import numpy as np
from scipy.sparse import lil_matrix, csc_matrix
from scipy.sparse.linalg import spsolve

class BaseImputer():
    def __call__(self, img: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Imputation function that fills masked voxels in a 3D volume.

        Args:
            img: Original image tensor with shape (C, H, W, D)
            mask: Binary mask tensor with shape (H, W, D). 0 indicates missing voxel,
                  1 indicates present voxel.

        Returns:
            (C, H, W, D) tensor where voxels with mask==1 keep original values,
            otherwise imputed values. Returned tensor is copied to CPU.
        """
        raise NotImplementedError("Please implement an imputation function or use an existing imputor.")

    def batched_call(self, img: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Batched version of the imputer.

        Args:
            img: Batch of original images with shape (B, C, H, W, D)
            mask: Batch of binary masks with shape (B, H, W, D)

        Returns:
            (B, C, H, W, D) tensor of imputed images
        """
        raise NotImplementedError("This imputer does not support the batched interface.")


# 3D neighbor weights definition (using 26-connectivity)
# Each neighbor: ((dh, dw, dd), weight)
# Face-sharing neighbors (6): weight 1/6
# Edge-sharing neighbors (12): weight 1/12
# Corner-sharing neighbors (8): weight 1/24
neighbors_weights_3d = []

# Face-sharing neighbors (6)
for offset in [(1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1)]:
    neighbors_weights_3d.append((offset, 1/6))

# Edge-sharing neighbors (12)
for offset in [(1,1,0), (1,-1,0), (-1,1,0), (-1,-1,0),
               (1,0,1), (1,0,-1), (-1,0,1), (-1,0,-1),
               (0,1,1), (0,1,-1), (0,-1,1), (0,-1,-1)]:
    neighbors_weights_3d.append((offset, 1/12))

# Corner-sharing neighbors (8)
for offset in [(1,1,1), (1,1,-1), (1,-1,1), (1,-1,-1),
               (-1,1,1), (-1,1,-1), (-1,-1,1), (-1,-1,-1)]:
    neighbors_weights_3d.append((offset, 1/24))


class NoisyLinearImputer3D(BaseImputer):
    def __init__(self, noise=0.01, weighting=neighbors_weights_3d):
        """
        Noisy linear imputation for 3D volumes.

        Args:
            noise: Magnitude of noise to add (absolute); 0 disables noise.
            weighting: List of neighbor voxel weights as (offset, weight) tuples.
        """
        self.noise = noise
        self.weighting = weighting
    
    @staticmethod 
    def add_offset_to_indices(indices, offset, mask_shape):
        """
        Add an offset to 1D indices (interpreted as 3D coordinates) and validate.
        Handles 3D coordinates (unlike 2D version).

        Args:
            indices: 1D array of indices
            offset: (dh, dw, dd) offset to apply
            mask_shape: Mask shape as (H, W, D)

        Returns:
            (valid_mask, new_indices)
        """
        # Convert 1D indices to 3D coordinates
        H, W, D = mask_shape
        cord2 = indices % D  # depth coordinate
        temp = indices // D
        cord1 = temp % W  # width coordinate
        cord0 = temp // W  # height coordinate

        # apply offset
        cord0 += offset[0]
        cord1 += offset[1]
        cord2 += offset[2]

        # boundary check
        valid = ~((cord0 < 0) | (cord1 < 0) | (cord2 < 0) | 
              (cord0 >= H) | (cord1 >= W) | (cord2 >= D))

        # convert 3D coordinates back to 1D indices
        new_indices = cord0 * W * D + cord1 * D + cord2
        
        return valid, new_indices

    @staticmethod 
    def setup_sparse_system(mask, img, neighbors_weights):
        """
        Set up a sparse linear system for 3D imputation.

        Args:
            mask: (H, W, D) mask indicating missing voxels
            img: (C, H, W, D) tensor of voxel values
            neighbors_weights: List of neighbor weights

        Returns:
            (A, b): System matrix of shape (N, N) and RHS of shape (N, C)
        """
        # flatten 3D volume to 1D
        maskflt = mask.flatten()
        imgflat = img.reshape((img.shape[0], -1))  # (C, H*W*D)

        # find indices to impute
        indices = np.argwhere(maskflt == 0).flatten()
        coords_to_vidx = np.zeros(len(maskflt), dtype=int)
        coords_to_vidx[indices] = np.arange(len(indices))

        numEquations = len(indices)
        A = lil_matrix((numEquations, numEquations))
        b = np.zeros((numEquations, img.shape[0]))
        sum_neighbors = np.ones(numEquations)

        # process each neighbor
        for n in neighbors_weights:
            offset, weight = n[0], n[1]
            
            # find valid neighbor coordinates
            valid, new_coords = NoisyLinearImputer3D.add_offset_to_indices(
                indices, offset, mask.shape
            )
            
            valid_coords = new_coords[valid]
            valid_ids = np.argwhere(valid == 1).flatten()
            
            # neighbors that have values (add to RHS)
            has_values_coords = valid_coords[maskflt[valid_coords] > 0.5]
            has_values_ids = valid_ids[maskflt[valid_coords] > 0.5]
            b[has_values_ids, :] -= weight * imgflat[:, has_values_coords].T
            
            # neighbors that are missing (add to system matrix on LHS)
            has_no_values = valid_coords[maskflt[valid_coords] < 0.5]
            variable_ids = coords_to_vidx[has_no_values]
            has_no_values_ids = valid_ids[maskflt[valid_coords] < 0.5]
            A[has_no_values_ids, variable_ids] = weight
            
            # adjust neighbor sum for neighbors outside boundaries
            sum_neighbors[np.argwhere(valid == 0).flatten()] -= weight

        # set diagonal elements
        A[np.arange(numEquations), np.arange(numEquations)] = -sum_neighbors
        
        return A, b

    def __call__(self, img: torch.Tensor, mask: torch.Tensor):
        """
        Linear imputation for a 3D volume.

        Args:
            img: Original image tensor with shape (C, H, W, D)
            mask: Mask tensor with shape (H, W, D)

        Returns:
            Imputed image tensor with shape (C, H, W, D)
        """
        imgflt = img.reshape(img.shape[0], -1)
        maskflt = mask.reshape(-1)
        indices_linear = np.argwhere(maskflt == 0).flatten()
        
        # set up and solve sparse linear system
        A, b = NoisyLinearImputer3D.setup_sparse_system(
            mask.numpy(), img.numpy(), self.weighting
        )
        res = torch.tensor(spsolve(csc_matrix(A), b), dtype=torch.float)

        # fill solution into the image
        img_infill = imgflt.clone()
        img_infill[:, indices_linear] = res.t() + self.noise * torch.randn_like(res.t())
            
        return img_infill.reshape_as(img)

    def batched_call(self, img: torch.Tensor, mask: torch.Tensor):
        """
        Batched implementation

        Args:
            img: (B, C, H, W, D) tensor
            mask: (B, H, W, D) tensor

        Returns:
            (B, C, H, W, D) tensor
        """
        res_list = []
        in_device = img.device
        for i in range(len(img)):
            res_list.append(self.__call__(img[i].cpu(), mask[i].cpu()))
        return torch.stack(res_list).to(in_device)


def _from_str(imputer_str):
    """Return a basic imputer from a string identifier."""
    if imputer_str == "linear":
        return NoisyLinearImputer3D()
    elif (imputer_str == "gan" or imputer_str == "gain"):
        raise ValueError("GAIN imputer cannot be created via default, because a pretrained model " +
                "needs to be passed. Please use the explicit constructor.")
    else:
        raise ValueError("Unknown imputer string. Please use {linear}.")
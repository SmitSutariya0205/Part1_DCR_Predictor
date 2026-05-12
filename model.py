import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv

# --------------------------------------------------
# Graph Neural Network
# --------------------------------------------------

class PyG_GCN(nn.Module):

    def __init__(self, in_features):

        super().__init__()

        self.conv1 = GCNConv(
            in_features,
            32
        )

        self.conv2 = GCNConv(
            32,
            1
        )

    def forward(self, x, edge_index):

        h = self.conv1(
            x,
            edge_index
        )

        h = torch.relu(h)

        h = self.conv2(
            h,
            edge_index
        )

        return torch.relu(h).squeeze()


# --------------------------------------------------
# Create edge_index
# --------------------------------------------------

def create_edge_index():

    edges = [

        # Left vertical column
        ('C1','C2'),
        ('C2','C3'),
        ('C3','C4'),

        # Bottom horizontal spine
        ('C4','C6'),
        ('C6','C8'),
        ('C8','C10'),
        ('C10','C13'),
        ('C13','C16'),
        ('C16','C19'),

        # Vertical connectors
        ('C5','C6'),
        ('C7','C8'),
        ('C9','C10'),

        # Right block vertical
        ('C11','C12'),
        ('C12','C13'),

        ('C14','C15'),
        ('C15','C16'),

        ('C17','C18'),
        ('C18','C19'),

        # Right block horizontal
        ('C11','C14'),
        ('C14','C17'),

        ('C12','C15'),
        ('C15','C18'),

        ('C13','C16'),
        ('C16','C19'),
    ]

    # --------------------------------------------------
    # Top beam
    # --------------------------------------------------

    edges += [

        ('C1','C5'),
        ('C5','C7'),
        ('C7','C9'),
        ('C9','C11')
    ]

    # --------------------------------------------------
    # Middle beam
    # --------------------------------------------------

    edges += [

        ('C12','C15'),
        ('C15','C18')
    ]

    # --------------------------------------------------
    # First floor replication
    # --------------------------------------------------

    edges_first = []

    for n1, n2 in edges:

        c1 = int(n1[1:])
        c2 = int(n2[1:])

        edges_first.append(
            (f'C{c1+19}', f'C{c2+19}')
        )

    # --------------------------------------------------
    # Second floor replication
    # --------------------------------------------------

    edges_second = []

    for n1, n2 in edges:

        c1 = int(n1[1:])
        c2 = int(n2[1:])

        edges_second.append(
            (f'C{c1+38}', f'C{c2+38}')
        )

    # --------------------------------------------------
    # Vertical connections between floors
    # --------------------------------------------------

    edges_vertical = []

    for i in range(1,20):

        edges_vertical.append(
            (f'C{i}', f'C{i+19}')
        )

        edges_vertical.append(
            (f'C{i+19}', f'C{i+38}')
        )

    # --------------------------------------------------
    # Combine all edges
    # --------------------------------------------------

    all_edges = (
        edges +
        edges_first +
        edges_second +
        edges_vertical
    )

    # --------------------------------------------------
    # Add isolated node self-loops
    # --------------------------------------------------

    all_edges += [

        ('C58', 'C58'),
        ('C59', 'C59'),
        ('C60', 'C60'),
        ('C61', 'C61')
    ]

    # --------------------------------------------------
    # Create node names
    # --------------------------------------------------

    node_names = [

        f'C{i}'
        for i in range(1,62)
    ]

    # --------------------------------------------------
    # Node to index mapping
    # --------------------------------------------------

    node_to_idx = {

        node:i
        for i, node in enumerate(node_names)
    }

    # --------------------------------------------------
    # Create edge_index
    # --------------------------------------------------

    edge_index_list = []

    for n1, n2 in all_edges:

        i = node_to_idx[n1]
        j = node_to_idx[n2]

        edge_index_list.append([i,j])
        edge_index_list.append([j,i])

    edge_index = torch.tensor(
        edge_index_list,
        dtype=torch.long
    ).t()

    return edge_index
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
import pandas as pd 
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import matplotlib.patches as patches
import networkx as nx
import plotly.graph_objs as go


df= pd.read_csv("/srv12t/educampos/Fraud_Detection/data_process/Source_UG_Empresa.csv")
df_labels = pd.read_csv("/srv12t/educampos/Fraud_Detection/data_process/Labels.csv")

raw_data = pd.read_csv("/srv12t/educampos/Fraud_Detection/data_process/Source_Empresa_Item.csv")



Graph = nx.from_pandas_edgelist(df=raw_data.head(100000),
                                       source="source",
                                       target="destination",
                                       edge_attr="measure",
                                       create_using=nx.DiGraph())

print(csr_matrix(nx.adjacency_matrix(Graph).toarray(),dtype=float))
U, s, Vh = svds(csr_matrix(nx.adjacency_matrix(Graph).toarray(),dtype=float),k=40)


from pandas.plotting import scatter_matrix
import matplotlib.pyplot as plt

# data = pd.DataFrame(U)
data = pd.DataFrame(Vh).T
scatter_matrix(data.loc[:,[i for i in range(20,30)]], figsize=(12,12), diagonal='hist')
plt.savefig("/srv12t/educampos/Fraud_Detection/licitações/teste2.png")
plt.show()
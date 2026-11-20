"""Global recurrent Transformer over visible edge records and a query record."""
import torch
from torch import nn
from src.models.recurrent import RecurrentTransformer


class StructuredTransformer(RecurrentTransformer):
    def __init__(self,width=128,attention_heads=4,ffn_width=512,dropout=0.):
        super().__init__(width,attention_heads,ffn_width,dropout)
        del self.token_embedding, self.position_embedding
        self.entity_embedding=nn.Embedding(24,width)
        self.relation_embedding=nn.Embedding(6,width)
        self.source_projection=nn.Linear(width,width,bias=False)
        self.target_projection=nn.Linear(width,width,bias=False)
        self.match_projection=nn.Linear(4,width,bias=False)
        self.query_type=nn.Parameter(torch.zeros(width))

    @staticmethod
    def validate_tokens(tokens):
        if not isinstance(tokens,torch.Tensor):raise TypeError('Only visible token tensors are accepted')
        if tokens.dtype!=torch.int64 or tokens.ndim!=2 or tokens.shape[1]!=100 or not len(tokens):
            raise ValueError('Expected nonempty int64 [batch,100]')
        edges=tokens[:,:96].reshape(-1,32,3)
        endpoints=torch.cat([edges[:,:,0],edges[:,:,2],tokens[:,97:99]],dim=1)
        if (bool(((endpoints<0)|(endpoints>=24)).any()) or bool(((edges[:,:,1]<24)|(edges[:,:,1]>29)).any())
                or bool((tokens[:,96]!=30).any()) or bool((tokens[:,99]!=31).any())):
            raise ValueError('Malformed entity/relation/marker grammar')
        return edges

    def endpoint_flags(self,tokens):
        edges=self.validate_tokens(tokens)
        return torch.stack([edges[:,:,i]==tokens[:,j,None] for i,j in ((0,97),(0,98),(2,97),(2,98))],dim=-1)

    def encode(self,tokens):
        edges=self.validate_tokens(tokens)
        flags=torch.stack([edges[:,:,i]==tokens[:,j,None] for i,j in ((0,97),(0,98),(2,97),(2,98))],dim=-1)
        source=self.source_projection(self.entity_embedding(edges[:,:,0]))
        target=self.target_projection(self.entity_embedding(edges[:,:,2]))
        edge=source+target+self.relation_embedding(edges[:,:,1]-24)+self.match_projection(flags.to(source.dtype))
        query=(self.source_projection(self.entity_embedding(tokens[:,97]))
               +self.target_projection(self.entity_embedding(tokens[:,98]))+self.query_type)
        return torch.cat([edge,query[:,None]],dim=1)

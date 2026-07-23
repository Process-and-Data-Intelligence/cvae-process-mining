import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from src.models.trace_cvae.spec import TraceCVAESpec

class Encoder(nn.Module):
    """PyTorch model for the encoder of a VAE (c_dim = 0) or Conditional VAE (c_dim > 0)"""
    def __init__(self, spec: TraceCVAESpec, activity_embedding: nn.Embedding, resource_embedding: nn.Embedding):
        super().__init__()
        self.spec = spec
        self.dropout = nn.Dropout(p=spec.dropout_p)

        self.attribute_embeddings = nn.ModuleDict({
            attr['name']: nn.Embedding(len(attr['possible_values']), spec.attribute_embedding_dim)
            for attr in spec.trace_attributes if attr['type'] == 'categorical'
        })
        self.has_attributes = len(spec.trace_attributes) > 0
        self.attribute_compressor = nn.Linear(spec.total_attribute_embedding_dim, spec.compressed_attribute_dim)

        # owned by the VAE and shared with the decoder
        self.activity_embedding = activity_embedding
        self.resource_embedding = resource_embedding

        self.trace_encoder = nn.LSTM(
            input_size=spec.event_dim,
            hidden_size=spec.control_flow_dim,
            num_layers=spec.num_lstm_layers,
            dropout=spec.dropout_p if spec.num_lstm_layers > 1 else 0,
            batch_first=True,
        )

        self.to_mean = nn.Linear(spec.trace_repr_dim + spec.c_dim, spec.z_dim)
        self.to_std = nn.Linear(spec.trace_repr_dim + spec.c_dim, spec.z_dim)

    def _embed_attributes(self, attributes):
        """Embed the trace attributes and compress them to a single vector"""
        if not self.has_attributes:
            return None
        
        embeds = []
        for attr in self.spec.trace_attributes:
            # If the attribute is categorical, use the embedding layer
            if attr['type'] == 'categorical':
                embeds.append(self.attribute_embeddings[attr['name']](attributes[attr['name']]))
            # If the attribute is numerical, just use the raw value (as a float)
            elif attr['type'] == 'numerical':
                embeds.append(attributes[attr['name']].unsqueeze(1).float())
            else:
                raise ValueError(f"Unknown trace attribute type: {attr['type']}")
        
        # Concatenate all attribute embeddings and compress them
        embeds = torch.cat(embeds, dim=1)
        return self.dropout(F.relu(self.attribute_compressor(embeds)))


    def _embed_control_flow(self, activities, timestamps, resources):
        """Embed the control flow of the trace: its activities, timestamps, and resources"""
        # Embed activities
        event_features = self.activity_embedding(activities)                    # (batch_size, max_trace_length, activity_embedding_dim)
        
        # Add a dimension (2D -> 3D) to timestamps to concatenate with event features
        timestamps = timestamps.unsqueeze(dim=2)                                # (batch_size, max_trace_length, 1)
        event_features = torch.cat((event_features, timestamps), dim=2)         # (batch_size, max_trace_length, activity_embedding_dim + 1)

        # Embed resources and concatenate with event features
        resource_embeds = self.resource_embedding(resources)                    # (batch_size, max_trace_length, resource_embedding_dim)
        event_features = torch.cat((event_features, resource_embeds), dim=2)    # (batch_size, max_trace_length, activity_embedding_dim + 1 + resource_embedding_dim)

        # Retrieve the lengths of the traces (number of events)
        trace_lengths = activities.argmax(dim=1).to('cpu')                      # (batch_size,)                         
        
        # Pack the padded sequence of event features for LSTM processing
        packed_events = pack_padded_sequence(event_features, trace_lengths, batch_first=True, enforce_sorted=False)
        # Pass the packed sequence through the LSTM to get the control flow representation
        packed_control_flow, _ = self.trace_encoder(packed_events)
        # Unpack the packed sequence back to a padded sequence
        control_flow, _ = pad_packed_sequence(packed_control_flow, batch_first=True)
        
        # Select the last hidden state of the LSTM for each trace, which corresponds to the control flow representation of the entire trace
        control_flow = control_flow[torch.arange(control_flow.shape[0]), trace_lengths-1]   # (batch_size, hidden_size)
        control_flow = self.dropout(control_flow)

        return control_flow

    def forward(self, x, c=None):
        """
        Compute the forward pass of the encoder.
        Args:
            - x: tuple of (attributes, activities, timestamps, resources)
            - c: conditional label, if the model is conditional
        Returns:
            - mean: mean of the latent distribution
            - std: standard deviation of the latent distribution
        """
        # Unpack the input
        attributes, activities, timestamps, resources = x

        # Embed the trace attributes and control flow
        attribute_embeds = self._embed_attributes(attributes)
        control_flow = self._embed_control_flow(activities, timestamps, resources)

        # Concatenate the attribute embeddings and control flow representation to form the trace representation
        trace_representation = torch.cat((attribute_embeds, control_flow), dim=1)

        # concat conditional label
        if self.spec.is_conditional:
            trace_representation = torch.cat((trace_representation, c), dim=1)
        # Compute the mean and standard deviation of the latent distribution
        return self.to_mean(trace_representation), self.to_std(trace_representation)


class Decoder(nn.Module):
    """PyTorch model for the decoder of a VAE (c_dim = 0) or Conditional VAE (c_dim > 0)"""
    def __init__(self, spec: TraceCVAESpec, activity_embedding, resource_embedding):
        super().__init__()

        self.spec = spec

        # owned by the VAE and shared with the encoder
        self.activity_embedding = activity_embedding
        self.resource_embedding = resource_embedding

        self.dropout = nn.Dropout(p=spec.dropout_p)

        trace_repr_dim = spec.trace_repr_dim

        # c_dim is 0 when the model is not conditional
        self.to_trace_repr = nn.Linear(spec.z_dim+spec.c_dim, trace_repr_dim)

        self.attribute_decoders = nn.ModuleDict()
        for trace_attribute in spec.trace_attributes:
            if trace_attribute['type'] == 'categorical':
                out_dim = len(trace_attribute['possible_values'])
            elif trace_attribute['type'] == 'numerical':
                out_dim = 1
            else:
                raise Exception(f'Unknown trace attribute type: {trace_attribute["type"]}')

            self.attribute_decoders[trace_attribute['name']] = nn.Sequential(
                nn.Linear(trace_repr_dim, trace_repr_dim//2),
                nn.ReLU(),
                self.dropout,
                nn.Linear(trace_repr_dim//2, out_dim),
            )

        self.activity_lstm = nn.LSTM(
            input_size=trace_repr_dim+spec.activity_embedding_dim,
            hidden_size=spec.control_flow_dim,
            num_layers=spec.num_lstm_layers,
            dropout=spec.dropout_p if spec.num_lstm_layers > 1 else 0,
            batch_first=True,
        )

        self.resource_lstm = nn.LSTM(
            input_size=trace_repr_dim+spec.activity_embedding_dim+spec.resource_embedding_dim,
            hidden_size=spec.control_flow_dim,
            num_layers=spec.num_lstm_layers,
            dropout=spec.dropout_p if spec.num_lstm_layers > 1 else 0,
            batch_first=True,
        )

        self.ts_lstm = nn.LSTM(
            input_size=trace_repr_dim+spec.activity_embedding_dim+1,
            hidden_size=spec.control_flow_dim,
            num_layers=spec.num_lstm_layers,
            dropout=spec.dropout_p if spec.num_lstm_layers > 1 else 0,
            batch_first=True,
        )

        self.activity_head = nn.Linear(spec.control_flow_dim, spec.num_activities)
        self.ts_head = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(spec.control_flow_dim, spec.control_flow_dim // 2),
            nn.ReLU(),
            self.dropout,
            nn.Linear(spec.control_flow_dim // 2, 1),
        )
        self.resource_head = nn.Linear(spec.control_flow_dim, spec.num_resources)


    def _decode_attributes(self, trace_repr):
        """Reconstruct the trace attributes from the trace representation"""
        attributes_rec = {}
        if not self.spec.has_trace_attributes:
            return attributes_rec

        for trace_attribute in self.spec.trace_attributes:
            attribute = self.attribute_decoders[trace_attribute['name']](trace_repr)   # (batch_size, out_dim)
            # Categorical attributes are reconstructed as a distribution over their possible values,
            # numerical attributes as a single value in [0, 1]
            attribute = F.softmax(attribute, dim=1) if trace_attribute['type'] == 'categorical' else F.sigmoid(attribute)
            attributes_rec[trace_attribute['name']] = attribute

        return attributes_rec

    def forward(self, z, c=None):
        """
        Compute the forward pass of the decoder.
        Args:
            - z: latent representation sampled from the encoder's distribution
            - c: conditional label, if the model is conditional
        Returns:
            - attributes_rec: reconstructed trace attributes, one tensor per attribute
            - activities_rec: reconstructed activities, one probability distribution per event
            - ts_rec: reconstructed timestamps, one value per event
            - resources_rec: reconstructed resources, one probability distribution per event
        """
        spec = self.spec

        # Concatenate the conditional label
        if spec.is_conditional:
            z = torch.cat((z, c), dim=1)

        # Expand the latent representation back into a trace representation
        trace_repr = self.dropout(F.relu(self.to_trace_repr(z)))                # (batch_size, trace_repr_dim)

        # Reconstruct the trace attributes
        attributes_rec = self._decode_attributes(trace_repr)

        # The constants below follow the batch, so the decoder needs no device of its own
        batch_size = trace_repr.shape[0]

        def initial_hidden():
            return (
                trace_repr.new_zeros(spec.num_lstm_layers, batch_size, spec.control_flow_dim),
                trace_repr.new_zeros(spec.num_lstm_layers, batch_size, spec.control_flow_dim),
            )

        # Seed the autoregressive generation with the end-of-trace activity and resource, and a zero timestamp
        eot_activity_embed = self.activity_embedding(torch.tensor([spec.num_activities-1], dtype=torch.int64, device=trace_repr.device)).repeat(batch_size, 1)   # (batch_size, activity_embedding_dim)
        eot_resource_embed = self.resource_embedding(torch.tensor([spec.num_resources-1], dtype=torch.int64, device=trace_repr.device)).repeat(batch_size, 1)   # (batch_size, resource_embedding_dim)
        ts_initial = trace_repr.new_zeros(batch_size, 1)                        # (batch_size, 1)

        activity_lstm_input = torch.cat((trace_repr, eot_activity_embed), dim=1).view(batch_size, 1, -1)   # (batch_size, 1, trace_repr_dim + activity_embedding_dim)
        activity_lstm_hidden = initial_hidden()

        resource_lstm_input = torch.cat((trace_repr, eot_activity_embed, eot_resource_embed), dim=1).view(batch_size, 1, -1)   # (batch_size, 1, trace_repr_dim + activity_embedding_dim + resource_embedding_dim)
        resource_lstm_hidden = initial_hidden()

        ts_lstm_input = torch.cat((trace_repr, eot_activity_embed, ts_initial), dim=1).view(batch_size, 1, -1)   # (batch_size, 1, trace_repr_dim + activity_embedding_dim + 1)
        ts_lstm_hidden = initial_hidden()
        decoder_activity_outputs, decoder_resource_outputs, decoder_ts_outputs = [], [], []

        activity_rec, resource_rec, ts_rec = eot_activity_embed, eot_resource_embed, ts_initial
        for _ in range(spec.max_trace_length):
            # Run the activity LSTM one step forward
            activity_lstm_output, activity_lstm_hidden = self.activity_lstm(activity_lstm_input, activity_lstm_hidden)   # (batch_size, 1, control_flow_dim)

            # Decode the LSTM output into an activity, then re-embed it to feed the following steps
            activity_rec = self.activity_head(activity_lstm_output)             # (batch_size, 1, num_activities)
            decoder_activity_outputs.append(activity_rec)
            activity_rec = activity_rec.view(activity_rec.shape[0], -1).argmax(dim=1)   # (batch_size,)
            activity_rec = self.activity_embedding(activity_rec)                # (batch_size, activity_embedding_dim)

            # Run the resource LSTM one step forward, conditioned on the activity just decoded
            resource_lstm_input = torch.cat((trace_repr, activity_rec, resource_rec), dim=1).view(batch_size, 1, -1)   # (batch_size, 1, trace_repr_dim + activity_embedding_dim + resource_embedding_dim)
            resource_lstm_output, resource_lstm_hidden = self.resource_lstm(resource_lstm_input, resource_lstm_hidden)   # (batch_size, 1, control_flow_dim)

            # Decode the LSTM output into a resource, then re-embed it to feed the following steps
            resource_rec = self.resource_head(resource_lstm_output)             # (batch_size, 1, num_resources)
            decoder_resource_outputs.append(resource_rec)
            resource_rec = resource_rec.view(resource_rec.shape[0], -1).argmax(dim=1)   # (batch_size,)
            resource_rec = self.resource_embedding(resource_rec)                # (batch_size, resource_embedding_dim)

            # Run the timestamp LSTM one step forward, conditioned on the activity just decoded
            ts_lstm_input = torch.cat((trace_repr, activity_rec, ts_rec), dim=1).view(batch_size, 1, -1)   # (batch_size, 1, trace_repr_dim + activity_embedding_dim + 1)
            ts_lstm_output, ts_lstm_hidden = self.ts_lstm(ts_lstm_input, ts_lstm_hidden)   # (batch_size, 1, control_flow_dim)

            # Decode the LSTM output into a timestamp
            ts_rec = self.ts_head(ts_lstm_output)                               # (batch_size, 1)
            decoder_ts_outputs.append(ts_rec)

            # Feed the activity decoded at step t as input to step t+1
            activity_lstm_input = torch.cat((trace_repr, activity_rec), dim=1).view(batch_size, 1, -1)   # (batch_size, 1, trace_repr_dim + activity_embedding_dim)

        # Stack the per-step outputs into a single tensor per component
        activities_rec = torch.cat(decoder_activity_outputs, dim=1)             # (batch_size, max_trace_length, num_activities)
        activities_rec = F.softmax(activities_rec, dim=2)

        resources_rec = torch.cat(decoder_resource_outputs, dim=1)              # (batch_size, max_trace_length, num_resources)
        resources_rec = F.softmax(resources_rec, dim=2)

        ts_rec = torch.cat(decoder_ts_outputs, dim=1)                           # (batch_size, max_trace_length)

        return attributes_rec, activities_rec, ts_rec, resources_rec


class TraceCVAE(nn.Module):
    """
    PyTorch model for a trace-level VAE (c_dim = 0) or Conditional VAE (c_dim > 0)

    (attributes, activities) -> (attribute_embeds, event_features) -> (attribute_embeds, control_flow)
    -> trace_repr -> z -> trace_repr (reconstructed) -> (attributes_rec, event_features_rec) -> (attributes_rec, activities_rec)
    """
    def __init__(self, spec: TraceCVAESpec):
        super().__init__()

        self.spec = spec

        # Shared between the encoder and decoder, so owned by the VAE itself
        self.activity_embedding = nn.Embedding(
            spec.num_activities + 1, spec.activity_embedding_dim, padding_idx=spec.num_activities,
        )
        self.resource_embedding = nn.Embedding(
            spec.num_resources + 1, spec.resource_embedding_dim, padding_idx=spec.num_resources,
        )

        self.encoder = Encoder(spec, self.activity_embedding, self.resource_embedding)
        self.decoder = Decoder(spec, self.activity_embedding, self.resource_embedding)

    @property
    def z_dim(self) -> int:
        return self.spec.z_dim

    @property
    def is_conditional(self) -> bool:
        return self.spec.is_conditional

    # p(z|x,c)
    def encode(self, x, c=None):
        """Compute the mean and standard deviation of the latent distribution given the input trace and optional conditional label"""
        return self.encoder(x, c)

    # p(x|z,c)
    def decode(self, z, c=None):
        """Reconstruct the trace given the latent representation and optional conditional label"""
        return self.decoder(z, c)

    def forward(self, x, c=None):
        mean, std = self.encode(x, c)
        epsilon = torch.randn_like(std)
        z = mean + std * epsilon # reparametrization trick
        
        return self.decode(z, c), mean, std
use crate::{engine, EmbeddedResource, Neighbor, NumberOfResult, Query, Resource, SearchResult};
use std::cell::RefCell;
use std::convert::TryInto;
use wasm_bindgen::prelude::*;

thread_local! {
    static LAST_ERROR: RefCell<Option<String>> = RefCell::new(None);
}

fn set_last_error(err: &anyhow::Error) {
    LAST_ERROR.with(|prev| {
        *prev.borrow_mut() = Some(err.to_string());
    });
}

#[wasm_bindgen]
pub struct Voy {
    index: engine::Index,
}

#[wasm_bindgen]
impl Voy {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        crate::utils::set_panic_hook();
        Self {
            index: engine::Index::new(),
        }
    }

    #[wasm_bindgen(js_name = lastError)]
    pub fn last_error() -> Option<String> {
        LAST_ERROR.with(|prev| prev.borrow_mut().take())
    }

    pub fn serialize(&self) -> Option<Vec<u8>> {
        // Serialize the data HashMap using serde_json
        let serialized_data = match serde_json::to_string(&self.index.data) {
            Ok(s) => s,
            Err(e) => {
                set_last_error(&anyhow::anyhow!("Failed to serialize data: {}", e));
                return None;
            }
        };

        // Serialize the KdTree using bincode
        let serialized_tree = match bincode::serialize(&self.index.tree) {
            Ok(bytes) => bytes,
            Err(e) => {
                set_last_error(&anyhow::anyhow!("Failed to serialize tree: {}", e));
                return None;
            }
        };

        // Combine the two serialized parts. We'll store the length of the data part first.
        let mut result = Vec::new();
        result.extend_from_slice(&(serialized_data.len() as u32).to_le_bytes());
        result.extend_from_slice(serialized_data.as_bytes());
        result.extend_from_slice(&serialized_tree);

        Some(result)
    }

    pub fn deserialize(serialized_index: &[u8]) -> Option<Voy> {
        // Read the length of the data part
        let data_len = u32::from_le_bytes(serialized_index[0..4].try_into().unwrap()) as usize;

        // Deserialize the data HashMap
        let data = match serde_json::from_slice(&serialized_index[4..4 + data_len]) {
            Ok(d) => d,
            Err(e) => {
                set_last_error(&anyhow::anyhow!("Failed to deserialize data: {}", e));
                return None;
            }
        };

        // Deserialize the KdTree
        let tree = match bincode::deserialize(&serialized_index[4 + data_len..]) {
            Ok(t) => t,
            Err(e) => {
                set_last_error(&anyhow::anyhow!("Failed to deserialize tree: {}", e));
                return None;
            }
        };

        Some(Voy {
            index: engine::Index { data, tree },
        })
    }

    pub fn add_batch(&mut self, resource: Resource) -> bool {
        match engine::add_batch(&mut self.index, &resource) {
            Ok(_) => true,
            Err(e) => {
                set_last_error(&e);
                false
            }
        }
    }

    pub fn search(&self, query: Query, k: NumberOfResult) -> SearchResult {
        let query: engine::Query = engine::Query::Embeddings(query);
        match engine::search(&self.index, &query, k) {
            Ok(neighbors) => {
                let neighbors: Vec<Neighbor> = neighbors
                    .into_iter()
                    .map(|x| Neighbor {
                        id: x.id,
                        title: x.title,
                        url: x.url,
                        distance: x.distance,
                    })
                    .collect();
                SearchResult { neighbors }
            }
            Err(e) => {
                set_last_error(&e);
                SearchResult { neighbors: vec![] }
            }
        }
    }

    pub fn add(&mut self, embedded_resource: EmbeddedResource) -> bool {
        match engine::add_single_embedding(&mut self.index, &embedded_resource) {
            Ok(_) => true,
            Err(e) => {
                set_last_error(&e);
                false
            }
        }
    }

    pub fn remove(&mut self, resource: Resource) -> bool {
        for embedded_resource in resource.embeddings {
            match engine::remove_single_embedding(&mut self.index, &embedded_resource) {
                Ok(_) => {},
                Err(e) => {
                    set_last_error(&e);
                    return false;
                }
            }
        }
        true
    }

    pub fn clear(&mut self) {
        engine::clear(&mut self.index);
    }

    pub fn size(&self) -> usize {
        engine::size(&self.index)
    }
}

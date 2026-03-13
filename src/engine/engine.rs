use crate::{Resource, EmbeddedResource};
use kiddo::float::{distance::squared_euclidean, kdtree::KdTree};
use serde::{Deserialize, Serialize};
use std::{collections::HashMap, convert::TryInto};

use super::hash;

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq, Hash)]

pub struct Document {
    pub id: String,
    pub title: String,
    pub url: String,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub enum Query {
    // TODO: support query in string
    // Phrase(String)
    Embeddings(Vec<f32>),
}

// Wasm has a 4GB memory limit. Should make sure the bucket size and capacity
// doesn't exceed it and cause stack overflow.
// More detail: https://v8.dev/blog/4gb-wasm-memory
const BUCKET_SIZE: usize = 32;

pub type Tree = KdTree<f32, u64, 1024, BUCKET_SIZE, u16>;

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct Index {
    // "IDX" is set to u16 to optimize CPU cache.
    // Read more: https://github.com/sdd/kiddo/blob/7a0bb6ecce39963b27ffdca913c6be7a265e3523/src/types.rs#L35
    pub tree: Tree,
    pub data: HashMap<u64, Document>,
}

impl Index {
    pub fn new() -> Self {
        Self {
            tree: KdTree::new(),
            data: HashMap::new(),
        }
    }
}



#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct SearchResultDocument {
    pub id: String,
    pub title: String,
    pub url: String,
    pub distance: f32,
}

pub fn search<'a>(index: &'a Index, query: &'a Query, k: usize) -> anyhow::Result<Vec<SearchResultDocument>> {
    let mut query_vec: Vec<f32> = match query {
        Query::Embeddings(q) => q.to_owned(),
    };
    query_vec.resize(1024, 0.0);

    let query_arr: &[f32; 1024] = match query_vec.as_slice().try_into() {
        Ok(q) => q,
        Err(e) => {
            return Err(anyhow::anyhow!(
                "Failed to convert search query vector of size {} to [f32; 1024]: {}",
                query_vec.len(),
                e
            ));
        }
    };

    // Safeguard: Don't request more neighbors than exist in the index.
    let num_items = index.tree.size();
    let effective_k = std::cmp::min(k, num_items.try_into().unwrap_or(k));

    let neighbors = index.tree.nearest_n(query_arr, effective_k, &squared_euclidean);

    let mut result: Vec<SearchResultDocument> = vec![];
    let mut seen_ids = std::collections::HashSet::new();

    for neighbor in &neighbors {
        if let Some(document) = index.data.get(&neighbor.item) {
            if seen_ids.insert(document.id.clone()) {
                result.push(SearchResultDocument {
                    id: document.id.to_owned(),
                    title: document.title.to_owned(),
                    url: document.url.to_owned(),
                    distance: neighbor.distance,
                });
            }
        }
    }

    Ok(result)
}

pub fn add_single_embedding<'a>(index: &'a mut Index, embedded_resource: &'a EmbeddedResource) -> anyhow::Result<()> {
    let mut embeddings = embedded_resource.embeddings.clone();

    // Normalize the vector
    let magnitude = (embeddings.iter().map(|val| val * val).sum::<f32>()).sqrt();
    if magnitude > 0.0 {
        for val in embeddings.iter_mut() {
            *val /= magnitude;
        }
    }

    embeddings.resize(1024, 0.0);

    let query: &[f32; 1024] = match embeddings.as_slice().try_into() {
        Ok(q) => q,
        Err(e) => {
            return Err(anyhow::anyhow!(
                "Failed to convert embedding vector of size {} to [f32; 1024] for resource id {}: {}",
                embeddings.len(),
                embedded_resource.id,
                e
            ));
        }
    };
    let doc = Document {
        id: embedded_resource.id.to_owned(),
        title: embedded_resource.title.to_owned(),
        url: embedded_resource.url.to_owned(),
    };
    let id = hash(&doc);
    index.data.insert(id, doc);
    index.tree.add(query, id);
    Ok(())
}

pub fn add_batch<'a>(index: &'a mut Index, resource: &'a Resource) -> anyhow::Result<()> {
    for item in &resource.embeddings {
        add_single_embedding(index, item)?;
    }
    Ok(())
}

pub fn remove_single_embedding<'a>(index: &'a mut Index, embedded_resource: &'a EmbeddedResource) -> anyhow::Result<()> {
    let mut embeddings = embedded_resource.embeddings.clone();
    embeddings.resize(1024, 0.0);

    let query: &[f32; 1024] = match embeddings.as_slice().try_into() {
        Ok(q) => q,
        Err(e) => {
            return Err(anyhow::anyhow!(
                "Failed to convert embedding vector of size {} to [f32; 1024] for resource id {}: {}",
                embeddings.len(),
                embedded_resource.id,
                e
            ));
        }
    };
    let id = hash(&Document {
        id: embedded_resource.id.to_owned(),
        title: embedded_resource.title.to_owned(),
        url: embedded_resource.url.to_owned(),
    });

    index.tree.remove(query, id);
    index.data.remove(&id);
    Ok(())
}



pub fn clear<'a>(index: &'a mut Index) {
    // simply assign a new tree and data because traversing the nodes to perform removal is the only alternative.
    // Kiddo provides only basic removal. See more: https://github.com/sdd/kiddo/issues/76
    index.tree = KdTree::new();
    index.data = HashMap::new();
}

pub fn size<'a>(index: &'a Index) -> usize {
    index.data.len()
}

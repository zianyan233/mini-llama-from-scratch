// Original synthetic binary-format / tokenizer regressions. No downloaded model.
#include "loader.h"
#include "tokenizer.h"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs=std::filesystem;
namespace {
void require(bool ok,const std::string& what){if(!ok)throw std::runtime_error(what);}
void near(float x,float y,const std::string& what){
    if(!std::isfinite(x)||std::abs(x-y)>1e-6f)
        throw std::runtime_error(what+": got "+std::to_string(x)+", expected "+std::to_string(y));
}
struct TempDir {
    fs::path path;
    TempDir() {
        auto ticks=std::chrono::steady_clock::now().time_since_epoch().count();
        path=fs::temp_directory_path()/("mini-llama-regression-"+std::to_string(ticks));
        require(fs::create_directory(path),"cannot create test-only temp directory");
    }
    ~TempDir(){std::error_code ec;fs::remove_all(path,ec);}
};
using Bytes=std::vector<unsigned char>;
void u32(Bytes& x,std::uint32_t n){
    for(unsigned i=0;i<4;++i)x.push_back(static_cast<unsigned char>((n>>(i*8))&255u));
}
void i32(Bytes& x,std::int32_t n){u32(x,std::bit_cast<std::uint32_t>(n));}
void f32(Bytes& x,float n){u32(x,std::bit_cast<std::uint32_t>(n));}
void patch_i32(Bytes& x,std::size_t off,std::int32_t n){
    require(off+4<=x.size(),"test offset");
    auto b=std::bit_cast<std::uint32_t>(n);
    for(unsigned i=0;i<4;++i)x[off+i]=static_cast<unsigned char>((b>>(i*8))&255u);
}
void save(const fs::path& path,const Bytes& bytes){
    std::ofstream out(path,std::ios::binary | std::ios::trunc);
    if(!bytes.empty())out.write(reinterpret_cast<const char*>(bytes.data()),static_cast<std::streamsize>(bytes.size()));
    require(static_cast<bool>(out),"failed writing tiny test binary");
}
constexpr int D=8,H=12,NH=4,KVH=2,HEAD_DIM=D/NH,KVD=KVH*HEAD_DIM,VOCAB=6,SEQ=8;
float pat(int seed,std::size_t i){return static_cast<float>(static_cast<int>((i*13+seed*7)%31)-15)*0.025f;}
void arr(Bytes& x,int seed,std::size_t n){for(std::size_t i=0;i<n;++i)f32(x,pat(seed,i));}
void norm(Bytes& x,int seed){for(int j=0;j<D;++j)f32(x,1.0f+pat(seed,j));}
Bytes make_model(bool untied,bool tails,int kv_heads=KVH){
    Bytes b; const int kdim=(D/NH)*kv_heads;
    for(int n:{D,H,1,NH,kv_heads,untied?-VOCAB:VOCAB,SEQ})i32(b,n);
    arr(b,1,VOCAB*D);norm(b,2);arr(b,3,D*D);arr(b,4,kdim*D);arr(b,5,kdim*D);
    arr(b,6,D*D);norm(b,7);arr(b,8,H*D);arr(b,9,D*H);arr(b,10,H*D);norm(b,11);
    if(tails) {
        for(int j=0;j<SEQ*HEAD_DIM/2;++j)f32(b,1.0f);
        for(int j=0;j<SEQ*HEAD_DIM/2;++j)f32(b,0.0f);
    }
    if(untied && tails)arr(b,17,VOCAB*D);
    return b;
}
void check_weights(const LLaMAModel& m,bool untied,int kv_heads) {
    const int kd=kv_heads*HEAD_DIM;
    require(m.config.dim==D && m.config.hidden_dim==H && m.config.n_layers==1 &&
            m.config.n_heads==NH && m.config.n_kv_heads==kv_heads &&
            m.config.vocab_size==VOCAB && m.config.seq_len==SEQ,"parsed header/config");
    require(m.layers.size()==1 && m.caches.size()==1,"one layer and cache");
    require(m.token_embedding_table.rows==VOCAB && m.token_embedding_table.cols==D,"embedding shape");
    near(m.token_embedding_table(3,4),pat(1,3*D+4),"embedding file row-major");
    auto& w=m.layers[0];
    require(w.w_k.rows==D && w.w_k.cols==static_cast<std::size_t>(kd),"GQA Wk exact shape");
    require(w.w_v.rows==D && w.w_v.cols==static_cast<std::size_t>(kd),"GQA Wv exact shape");
    near(w.w_q(4,2),pat(3,2*D+4),"Wq transpose");
    near(w.w_k(5,1),pat(4,1*D+5),"Wk transpose");
    near(w.w_v(7,0),pat(5,7),"Wv transpose");
    near(w.w_o(2,5),pat(6,5*D+2),"Wo transpose");
    near(w.w_gate(7,11),pat(8,11*D+7),"gate transpose");
    near(w.w_down(11,7),pat(9,7*H+11),"down transpose");
    near(w.w_up(2,10),pat(10,10*D+2),"up transpose");
    near(m.final_norm_w(0,4),1.0f+pat(11,4),"final norm");
    require(m.caches[0].key_cache.rows==SEQ && m.caches[0].key_cache.cols==static_cast<std::size_t>(kd)
            && m.caches[0].value_cache.cols==static_cast<std::size_t>(kd) &&
            m.caches[0].valid_tokens==0,"empty correct-width cache");
    if(untied) {
        require(m.classifier.rows==VOCAB && m.classifier.cols==D,"untied classifier present");
        near(m.classifier(5,7),pat(17,5*D+7),"untied classifier exact data");
    } else require(m.classifier.rows==0&&m.classifier.cols==0&&m.classifier.data.empty(),"tied classifier empty");
}
void checkpoint_tests(const fs::path& dir) {
    auto path=dir/"tiny-model.bin";
    LLaMAModel model;
    auto compact=make_model(false,false);
    save(path,compact);
    require(load_model(path.string(),model),"load valid GQA compact tied checkpoint");
    check_weights(model,false,KVH);
    auto tiedFull=make_model(false,true);
    save(path,tiedFull);
    require(load_model(path.string(),model),"load complete legacy RoPE tail");
    check_weights(model,false,KVH);
    Tensor logitsTied(1,VOCAB);
    forward(model,1,0,logitsTied);
    for(float v:logitsTied.data)require(std::isfinite(v),"tiny loaded tied logits finite");
    auto untied=make_model(true,true);
    save(path,untied);
    require(load_model(path.string(),model),"load signed negative vocab with classifier and complete tails");
    check_weights(model,true,KVH);
    Tensor logitsUntied(1,VOCAB);
    forward(model,1,0,logitsUntied);
    bool diff=false;
    for(std::size_t i=0;i<logitsUntied.data.size();++i) {
        require(std::isfinite(logitsUntied.data[i]),"tiny loaded untied logits finite");
        diff|=std::abs(logitsUntied.data[i]-logitsTied.data[i])>1e-5f;
    }
    require(diff,"untied classifier must actually affect logits, not silently tie embeddings");
    auto mha=make_model(false,false,NH);
    save(path,mha);
    require(load_model(path.string(),model),"load valid regular MHA tied checkpoint");
    check_weights(model,false,NH);
    require(!load_model(path.string(),model,64),"model memory admission cap must reject valid but over-budget checkpoint");
    check_weights(model,false,NH);
    // A failed file must leave an existing valid object usable and unchanged.
    auto invalid=[&](Bytes b,const std::string& why) {
        const auto embedding=model.token_embedding_table.data;
        const auto key=model.caches[0].key_cache.data;
        save(path,b);
        require(!load_model(path.string(),model),"invalid model accepted: "+why);
        check_weights(model,false,NH);
        require(model.token_embedding_table.data==embedding && model.caches[0].key_cache.data==key,
                "failed loader mutated previous valid model: "+why);
    };
    require(!load_model((dir/"missing.bin").string(),model),"missing checkpoint accepted");
    invalid({},"empty");
    invalid(Bytes(compact.begin(),compact.begin()+13),"truncated header");
    invalid(Bytes(compact.begin(),compact.end()-1),"truncated weight payload");
    auto junk=compact;junk.push_back(13);invalid(junk,"trailing non-RoPE byte");
    auto halfTail=compact;f32(halfTail,0.0f);invalid(halfTail,"partial RoPE tail");
    invalid(make_model(true,false),"untied checkpoint missing tails and classifier");
    auto shortClassifier=untied;shortClassifier.pop_back();invalid(shortClassifier,"truncated untied classifier");
    for(auto [off,value]:std::vector<std::pair<std::size_t,int>>{
            {0,0},{0,-8},{0,7},{0,std::numeric_limits<int>::max()},
            {4,0},{8,0},{12,0},{12,3},{12,8},{16,0},{16,3},
            {20,0},{20,2},{20,std::numeric_limits<int>::min()},{24,-1},{24,0}}){
        auto b=compact;patch_i32(b,off,value);
        invalid(b,"header field at offset "+std::to_string(off)+" set "+std::to_string(value));
    }
    auto nan=compact;patch_i32(nan,28,std::bit_cast<std::int32_t>(std::numeric_limits<float>::quiet_NaN()));
    invalid(nan,"nonfinite learned weight");
    auto inf=compact;patch_i32(inf,28,std::bit_cast<std::int32_t>(std::numeric_limits<float>::infinity()));
    invalid(inf,"infinite learned weight");
}
// The FFN projections exercise both multi-row slabs with a row remainder
// and file rows wider than the 64 KiB transpose scratch limit.
void bounded_transpose_tests(const fs::path& dir) {
    constexpr std::size_t d=6, h=16389, kv=2, seq=2, vocab=5;
    Bytes bytes;
    for (int n : {6, 16389, 1, 3, 1, 5, 2}) i32(bytes,n);
    arr(bytes,1,vocab*d); arr(bytes,2,d);
    arr(bytes,3,d*d); arr(bytes,4,kv*d); arr(bytes,5,kv*d); arr(bytes,6,d*d);
    arr(bytes,7,d);
    arr(bytes,8,h*d); arr(bytes,9,d*h); arr(bytes,10,h*d); arr(bytes,11,d);
    const auto path=dir/"wide-ffn.bin";
    save(path,bytes);
    // File is compact/tied: all floats after the seven int32s are learned weights.
    const std::size_t base_bytes=bytes.size()-28 + 2*seq*kv*sizeof(float)
                                 + sizeof(TransformerBlockWeights)+sizeof(KVCache);
    const std::size_t budget=base_bytes+64*1024;
    LLaMAModel model;
    require(load_model(path.string(),model,budget),"load wide FFN with bounded transpose budget");
    const auto& w=model.layers.at(0);
    require(w.w_gate.rows==d && w.w_gate.cols==h && w.w_up.rows==d && w.w_up.cols==h
            && w.w_down.rows==h && w.w_down.cols==d,"wide transposed matrix shapes");
    for (std::size_t row=0; row<h; ++row) {
        for (std::size_t col=0; col<d; ++col) {
            require(w.w_gate(col,row)==pat(8,row*d+col),"gate slab orientation");
            require(w.w_up(col,row)==pat(10,row*d+col),"up slab orientation");
            require(w.w_down(row,col)==pat(9,col*h+row),"down split-row orientation");
        }
    }
    for (std::size_t col=0; col<d; ++col)
        require(model.final_norm_w(0,col)==pat(11,col),"stream position after wide projections");
    require(!load_model(path.string(),model,budget-1),"one byte below estimated budget must reject");
    // A nonfinite value in the last projection's partial block must still be
    // checked, and a failed reload must retain the previously loaded model.
    const auto up_snapshot=model.layers[0].w_up.data;
    patch_i32(bytes,bytes.size()-(d+1)*sizeof(float),
              std::bit_cast<std::int32_t>(std::numeric_limits<float>::infinity()));
    save(path,bytes);
    require(!load_model(path.string(),model,budget),"late nonfinite projection element accepted");
    require(model.layers[0].w_up.data==up_snapshot,"failed wide-matrix reload changed weights");
}
struct Token {std::string text;float score;};
std::vector<Token> toy_vocab(){
    std::vector<Token> ts={{"<unk>",0},{"<s>",0},{"</s>",0}};
    const char* hex="0123456789ABCDEF";
    for(int i=0;i<256;++i){
        std::string tag="<0x00>";tag[3]=hex[i>>4];tag[4]=hex[i&15];ts.push_back({tag,-10});
    }
    for(auto t:std::vector<Token>{{"a",0},{"b",0},{"c",0},{"ab",5},{"bc",5},{"你",1},{" ",0}})
        ts.push_back(t);
    return ts;
}
Bytes tokenizer_bin(const std::vector<Token>& entries,int maxLength=16){
    Bytes b;i32(b,maxLength);
    for(const auto& t:entries){
        f32(b,t.score);i32(b,static_cast<std::int32_t>(t.text.size()));
        b.insert(b.end(),t.text.begin(),t.text.end());
    }
    return b;
}
std::string join_decode(const Tokenizer& tok,const std::vector<int>& ids){
    std::string out;for(int id:ids)out+=tok.decode(id);return out;
}
// Deliberately simple reference for ASCII-only synthetic vocabularies: find
// the highest-scoring valid adjacent pair by rescanning the whole list.
// Scanning left to right and replacing only on a strictly higher score
// makes the reference tie rule independent of the production heap.
std::vector<int> scalar_ascii_bpe(const Tokenizer& tok, const std::string& text,
                                  bool dummy_prefix) {
    std::vector<int> ids;
    if (text.empty()) return ids;
    if (dummy_prefix) ids.push_back(tok.token_to_id.at(" "));
    for (char c : text) ids.push_back(tok.token_to_id.at(std::string(1, c)));
    while (ids.size() > 1) {
        int best_id = -1;
        float best_score = -std::numeric_limits<float>::infinity();
        std::size_t best_pos = 0;
        for (std::size_t i = 0; i + 1 < ids.size(); ++i) {
            const auto merged = tok.vocab[ids[i]] + tok.vocab[ids[i + 1]];
            const auto it = tok.token_to_id.find(merged);
            if (it == tok.token_to_id.end() || it->second < 3) continue;
            const float score = tok.vocab_scores[it->second];
            if (best_id < 0 || score > best_score) {
                best_id = it->second;
                best_score = score;
                best_pos = i;
            }
        }
        if (best_id < 0) break;
        ids[best_pos] = best_id;
        ids.erase(ids.begin() + static_cast<std::ptrdiff_t>(best_pos + 1));
    }
    return ids;
}

void compact_bpe_test(const fs::path& dir) {
    const auto path = dir / "bpe-compact-tokenizer.bin";
    auto tokens = toy_vocab();
    for (const auto& t : std::vector<Token>{
            {"aa",2}, {"bb",2}, {"ac",2}, {"ca",2}, {"abc",7},
            {"bca",7}, {"cab",7}, {" a",5}, {"abab",5}, {"abca",3}}) {
        tokens.push_back(t);
    }
    save(path, tokenizer_bin(tokens));
    Tokenizer tok;
    require(tok.load(path.string(), static_cast<int>(tokens.size())),
            "load scalar BPE oracle fixture");
    const auto check_reference = [&](const std::string& text) {
        for (bool prefix : {false, true}) {
            require(tok.encode(text, prefix) == scalar_ascii_bpe(tok, text, prefix),
                    "compact BPE must match scalar merge order and ties");
        }
    };
    std::size_t reference_cases = 0;
    for (std::size_t len = 0, count = 1; len <= 6; ++len, count *= 3) {
        for (std::size_t code = 0; code < count; ++code) {
            auto v = code;
            std::string word(len, 'a');
            for (char& c : word) {
                c = static_cast<char>('a' + v % 3);
                v /= 3;
            }
            check_reference(word);
            reference_cases += 2;
        }
    }
    std::uint32_t state = 0x295833dU;
    for (std::size_t trial = 0; trial < 128; ++trial) {
        std::string word(7 + trial % 57, 'a');
        for (char& c : word) {
            state = state * 1664525U + 1013904223U;
            c = static_cast<char>('a' + (state >> 16) % 3);
        }
        check_reference(word);
        reference_cases += 2;
    }

    // A doubling vocabulary generates many stale heap candidates. Separately,
    // unmatched text exercises the highest possible live-node index, including
    // the extra dummy prefix, without an expensive scalar oracle on huge text.
    std::vector<Token> powers = {{"<unk>",0}, {"<s>",0}, {"</s>",0},
                                 {"a",0}, {"b",0}, {" ",0}};
    for (int k = 2; k <= 64; k *= 2)
        powers.push_back({std::string(k, 'a'), static_cast<float>(k)});
    save(path, tokenizer_bin(powers, 64));
    Tokenizer stress;
    require(stress.load(path.string(), static_cast<int>(powers.size())),
            "load compact BPE stress fixture");
    const auto merged = stress.encode(std::string(4096, 'a'));
    require(merged == std::vector<int>(64, stress.token_to_id.at(std::string(64, 'a'))),
            "stale merge candidates must preserve exact powers-of-two output");

    constexpr std::size_t input_limit = 1024 * 1024;
    const std::string long_text(input_limit, 'b');
    const int b_id = stress.token_to_id.at("b");
    const int space_id = stress.token_to_id.at(" ");
    {
        const auto ids = stress.encode(long_text);
        require(ids.size() == input_limit &&
                std::all_of(ids.begin(), ids.end(), [b_id](int id) { return id == b_id; }),
                "maximum input length must preserve every unmatched node");
    }
    {
        const auto ids = stress.encode(long_text, true);
        require(ids.size() == input_limit + 1 && ids.front() == space_id &&
                std::all_of(ids.begin() + 1, ids.end(), [b_id](int id) { return id == b_id; }),
                "maximum input plus dummy prefix must preserve the final node");
    }
    bool threw = false;
    try { (void)stress.encode(long_text + "b"); }
    catch (const std::runtime_error&) { threw = true; }
    require(threw, "over-limit input must still reject");
    std::cout << reference_cases << " independent scalar BPE comparisons passed\n";
}
void tokenizer_tests(const fs::path& dir) {
    auto path=dir/"tiny-tokenizer.bin";
    auto tokens=toy_vocab();auto good=tokenizer_bin(tokens);
    save(path,good);Tokenizer tok;
    int n=static_cast<int>(tokens.size());
    require(tok.load(path.string(),n),"valid tiny tokenizer");
    require(tok.vocab_size==n && tok.vocab.size()==tokens.size(),"tokenizer loaded exact count");
    const int abase=3+256;
    auto ids=tok.encode("abc");
    require(ids==std::vector<int>({abase+3,abase+2}),"BPE tie must take leftmost ab, then c");
    require(join_decode(tok,ids)=="abc","BPE round trip");
    const std::string text="你好!🙂";
    auto utf=tok.encode(text);
    require(!utf.empty() && utf.front()==abase+5,"UTF8 direct code point chosen before fallback");
    require(join_decode(tok,utf)==text,"UTF8 and byte fallback exact round trip");
    auto bytes=tok.encode("Z");
    require(bytes==std::vector<int>({static_cast<int>('Z')+3}) && tok.decode(bytes[0])=="Z",
            "byte tag ID and raw-byte decode");
    require(tok.decode(1).empty() && tok.decode(2).empty() && tok.decode(-1).empty()
            && tok.decode(n).empty(),"BOS/EOS/out-of-range decode");
    require(tok.encode("").empty(),"empty encoding");
    const std::string nul(1,'\0');
    require(tok.encode(nul)==std::vector<int>({3}) && tok.decode(3)==nul,
            "explicit raw byte fallback preserves NUL");
    const int spaceId=abase+6;
    require(tok.decode(spaceId,1).empty()&&tok.decode(spaceId,3)==" ",
            "dummy prefix consumes one ordinary leading space only after BOS");
    require(tok.encode("abc",false)==ids,"default no-prefix preserved");
    auto pref=tok.encode("abc",true);
    require(join_decode(tok,pref)==" abc","explicit dummy-prefix mode");
    auto invalid=[&](Bytes b,const std::string& why) {
        auto previous=tok.vocab;save(path,b);
        require(!tok.load(path.string(),n),"invalid tokenizer accepted: "+why);
        require(tok.vocab_size==n && tok.vocab==previous && tok.encode("abc")==ids,
                "failed tokenizer load mutated previous instance: "+why);
    };
    require(!tok.load((dir/"missing-tokenizer.bin").string(),n),"missing tokenizer accepted");
    invalid({},"empty");
    auto shortFile=good;shortFile.pop_back();invalid(shortFile,"truncated token");
    auto trail=good;trail.push_back(0);invalid(trail,"trailing byte");
    auto badlen=good;patch_i32(badlen,8,-1);invalid(badlen,"negative token length");
    auto hugeLen=good;patch_i32(hugeLen,8,std::numeric_limits<int>::max());invalid(hugeLen,"huge token length");
    auto zeroLen=good;patch_i32(zeroLen,8,0);invalid(zeroLen,"zero token length");
    auto maxneg=good;patch_i32(maxneg,0,-1);invalid(maxneg,"negative max token length");
    auto maxshort=good;patch_i32(maxshort,0,1);invalid(maxshort,"declared max shorter than pieces");
    auto score=good;patch_i32(score,4,std::bit_cast<std::int32_t>(std::numeric_limits<float>::quiet_NaN()));
    invalid(score,"nonfinite score");
    auto dup=tokens;dup.back().text=dup.front().text;invalid(tokenizer_bin(dup),"duplicate token text");
    require(!tok.load(path.string(),-1),"negative vocab accepted");
    require(tok.vocab_size==n && tok.encode("abc")==ids,"bad size load changed valid tokenizer");
    Tokenizer partial;auto small=tokenizer_bin({{"<unk>",0},{"<s>",0},{"</s>",0},{"a",1}});
    save(path,small);require(partial.load(path.string(),4),"valid partial byte vocabulary");
    bool threw=false;try{(void)partial.encode("Z");}catch(const std::exception&){threw=true;}
    require(threw,"missing byte fallback must throw instead of using unsafe ID");
}
}
int main(){
    try{TempDir dir;checkpoint_tests(dir.path);bounded_transpose_tests(dir.path);tokenizer_tests(dir.path);compact_bpe_test(dir.path);
        std::cout<<"synthetic checkpoint/tokenizer regressions PASS\n";return 0;
    }catch(const std::exception& e){std::cerr<<"checkpoint regression FAIL: "<<e.what()<<"\n";return 1;}
}

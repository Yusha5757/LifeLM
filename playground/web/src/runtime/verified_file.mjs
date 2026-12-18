export async function verifiedFile(file, expected, maxBytes){
 if(!file||!expected||!Number.isSafeInteger(expected.bytes)||expected.bytes<1||expected.bytes>maxBytes||file.size!==expected.bytes||!/^[a-f0-9]{64}$/.test(expected.sha256))throw Error('File identity or size mismatch');
 const data=new Uint8Array(await file.arrayBuffer());
 const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',data)),n=>n.toString(16).padStart(2,'0')).join('');
 if(hash!==expected.sha256)throw Error('SHA-256 mismatch');return data;
}
